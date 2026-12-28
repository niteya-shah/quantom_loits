#include <ittnotify.h>
void loits_resume(void) { __itt_resume(); }
void loits_pause(void) { __itt_pause(); }
