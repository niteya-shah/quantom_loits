from pathlib import Path
from collections import defaultdict

import torch
from torch.profiler import record_function


class RegionHooks:
    def __init__(self, module, prefix="loits", device="cpu"):
        self.handles = []
        self.forward_contexts = {}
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
            with record_function(f"{prefix}::backward_begin::{name}"):
                pass

        def backward_post(*_):
            self._synchronize()
            with record_function(f"{prefix}::backward_end::{name}"):
                pass

        self.handles.extend(
            [
                module.register_forward_pre_hook(forward_pre),
                module.register_forward_hook(forward_post),
                module.register_full_backward_pre_hook(backward_pre),
                module.register_full_backward_hook(backward_post),
            ]
        )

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

    def run(self, trainer, warmup=5, iterations=10, trace_path=None):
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
            for _ in range(iterations):
                with record_function("gan::training_iteration"):
                    trainer.step()
                    self.synchronize()

        if trace_path:
            path = Path(trace_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            prof.export_chrome_trace(str(path))
        return prof

    @staticmethod
    def backward_spans(events):
        markers = defaultdict(list)
        nodes = defaultdict(list)
        for event in events:
            if "::backward_begin::" in event.name or "::backward_end::" in event.name:
                prefix, kind, name = event.name.split("::")
                markers[(prefix, name, event.thread)].append((event, kind))
            elif event.name.startswith("autograd::engine::evaluate_function:"):
                nodes[event.thread].append(event)

        spans = []
        for (prefix, name, thread), pairs in markers.items():
            pairs.sort(key=lambda pair: pair[0].time_range.start)
            if len(pairs) % 2:
                raise RuntimeError(f"Unpaired backward markers for {name}")
            for (begin, first), (end, last) in zip(pairs[::2], pairs[1::2]):
                start = begin.time_range.end
                stop = end.time_range.start
                if first != "backward_begin" or last != "backward_end" or stop < start:
                    raise RuntimeError(f"Invalid backward markers for {name}")
                device_ms = sum(
                    event.device_time_total
                    for event in nodes[thread]
                    if start <= event.time_range.start and event.time_range.end <= stop
                ) / 1000.0
                spans.append((begin, f"{prefix}::backward::{name}", start, stop, device_ms))

        spans.sort(key=lambda span: span[2])
        for first, second in zip(spans, spans[1:]):
            if first[3] > second[2]:
                raise RuntimeError(f"Overlapping backward regions: {first[1]} and {second[1]}")
        return spans

    @staticmethod
    def rows(prof, metadata):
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
            if "::backward_begin::" in event.name or "::backward_end::" in event.name:
                continue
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
        for begin, name, start, stop, device_ms in TrainingProfiler.backward_spans(events):
            occurrence = occurrences.get(name, 0)
            occurrences[name] = occurrence + 1
            rows.append(dict(
                metadata,
                region=name,
                occurrence=occurrence,
                event_id=begin.id,
                parent_event_id="",
                parent_region="",
                thread_id=begin.thread,
                sequence_nr=begin.sequence_nr,
                start_us=start,
                end_us=stop,
                cpu_ms=(stop - start) / 1000.0,
                device_ms=device_ms,
                self_cpu_ms="",
                self_device_ms="",
            ))
        return rows
