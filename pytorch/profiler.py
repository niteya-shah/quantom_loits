from pathlib import Path
from time import perf_counter_ns

import torch
from torch.profiler import record_function


class RegionHooks:
    def __init__(self, module, prefix="loits", device="cpu"):
        self.handles = []
        self.forward_contexts = {}
        self.backward_pending = {}
        self.backward_timings = []
        self.iteration = None
        self.device = torch.device(device)
        core = module.core if hasattr(module, "core") else module
        for name in core.region_names:
            region = getattr(core, name)
            self._attach(region, name, prefix)

    def _synchronize(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elif self.device.type == "xpu":
            torch.xpu.synchronize(self.device)

    def _attach(self, module, name, prefix):
        key = id(module)

        def forward_pre(*_):
            self._synchronize()
            ctx = record_function(f"{prefix}::forward::{name}")
            ctx.__enter__()
            self.forward_contexts.setdefault(key, []).append(ctx)

        def forward_post(*_):
            self._synchronize()
            self.forward_contexts[key].pop().__exit__(None, None, None)

        def backward_pre(*_):
            self._synchronize()
            if self.iteration is not None:
                self.backward_pending.setdefault(key, []).append(perf_counter_ns())

        def backward_post(*_):
            self._synchronize()
            if self.iteration is not None:
                stop = perf_counter_ns()
                start = self.backward_pending[key].pop()
                if not self.backward_pending[key]:
                    del self.backward_pending[key]
                self.backward_timings.append(
                    (self.iteration, f"{prefix}::backward::{name}", start, stop)
                )

        self.handles.extend(
            [
                module.register_forward_pre_hook(forward_pre),
                module.register_forward_hook(forward_post),
                module.register_full_backward_pre_hook(backward_pre),
                module.register_full_backward_hook(backward_post),
            ]
        )

    def begin_iteration(self, iteration):
        self.iteration = iteration

    def end_iteration(self):
        if self.backward_pending:
            raise RuntimeError("Unfinished backward regions")
        self.iteration = None

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


class TrainingProfiler:
    def __init__(self, device):
        self.device = torch.device(device)

    def activities(self):
        activities = [torch.profiler.ProfilerActivity.CPU]
        activity = getattr(torch.profiler.ProfilerActivity, self.device.type.upper(), None)
        if self.device.type != "cpu" and activity is not None:
            activities.append(activity)
        return activities

    def synchronize(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elif self.device.type == "xpu":
            torch.xpu.synchronize(self.device)

    def run(self, trainer, warmup=5, iterations=10, trace_path=None, hooks=None):
        for _ in range(warmup):
            trainer.step()
        self.synchronize()

        with torch.profiler.profile(
            activities=self.activities(),
            record_shapes=False,
            profile_memory=False,
            with_stack=False,
            acc_events=True,
        ) as prof:
            for iteration in range(iterations):
                with record_function("gan::training_iteration"):
                    if hooks is not None:
                        hooks.begin_iteration(iteration)
                    trainer.step()
                    self.synchronize()
                    if hooks is not None:
                        hooks.end_iteration()

        if trace_path:
            path = Path(trace_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            prof.export_chrome_trace(str(path))
        return prof

    @staticmethod
    def rows(prof, metadata, hooks=None):
        metadata = dict(metadata, region_timing="synchronized_wall")
        rows = []
        occurrences = {}

        def relevant(name):
            return name.startswith("gan::") or name.startswith("loits::")

        def relevant_parent(event):
            parent = event.cpu_parent
            while parent is not None and not relevant(parent.name):
                parent = parent.cpu_parent
            return parent

        events = prof.events()
        for event in events:
            if not relevant(event.name):
                continue
            if float(event.cpu_time_total or 0.0) <= 0.0:
                continue
            occurrence = occurrences.get(event.name, 0)
            occurrences[event.name] = occurrence + 1
            parent = relevant_parent(event)
            rows.append(
                dict(
                    metadata,
                    region=event.name,
                    occurrence=occurrence,
                    event_id=event.id,
                    parent_event_id=parent.id if parent is not None else "",
                    parent_region=parent.name if parent is not None else "",
                    thread_id=event.thread,
                    sequence_nr=event.sequence_nr,
                    start_us=event.time_range.start,
                    end_us=event.time_range.end,
                    cpu_ms=event.cpu_time_total / 1000.0,
                    device_ms=event.device_time_total / 1000.0,
                    self_cpu_ms=event.self_cpu_time_total / 1000.0,
                    self_device_ms=event.self_device_time_total / 1000.0,
                )
            )
        if hooks is not None:
            roots = {row["occurrence"]: row["event_id"] for row in rows
                     if row["region"] == "gan::training_iteration"}
            timings = sorted(hooks.backward_timings, key=lambda timing: timing[2])
            for first, second in zip(timings, timings[1:]):
                if first[0] == second[0] and first[3] > second[2]:
                    raise RuntimeError(f"Overlapping backward hook timings: {first[1]} and {second[1]}")
            for iteration, name, start, stop in timings:
                occurrence = occurrences.get(name, 0)
                occurrences[name] = occurrence + 1
                rows.append(dict(
                    metadata,
                    region=name,
                    occurrence=occurrence,
                    event_id=f"backward-{name}-{occurrence}",
                    parent_event_id=roots[iteration],
                    parent_region="gan::training_iteration",
                    thread_id="",
                    sequence_nr="",
                    start_us="",
                    end_us="",
                    cpu_ms=(stop - start) / 1e6,
                    device_ms="",
                    self_cpu_ms="",
                    self_device_ms="",
                ))
        return rows
