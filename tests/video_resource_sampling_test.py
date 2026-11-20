"""An exiting process must not turn completed GPU work into a launcher failure."""
import sys
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from run_video_uvc_stability import process_memory

missing = {}
status = 'VmRSS:\t1024 kB\nThreads:\t2\n'
with patch.object(Path, 'read_text', return_value=status), \
     patch.object(Path, 'iterdir', side_effect=PermissionError('process exiting')):
    assert process_memory(123, missing) is None
assert missing == {'PermissionError': 1}
# /proc/<pid>/stat fields 14 and 15 are user and system CPU ticks.
stat = '123 (worker ) 1) S 1 1 1 0 0 0 0 0 0 0 125 50 0 0\n'
with patch.object(Path, 'read_text', side_effect=[status, stat]), \
     patch('run_video_uvc_stability.CPU_CLOCK_TICKS_PER_SECOND', 100), \
     patch.object(Path, 'iterdir', return_value=iter([Path('0'), Path('1')])):
    assert process_memory(123, missing) == {
        'VmRSS': 1024, 'Threads': 2, 'fds': 2,
        'cpu_user_seconds': 1.25, 'cpu_system_seconds': 0.5,
        'cpu_total_seconds': 1.75,
    }
print('PASS: inaccessible exit-time /proc sample recorded; normal sample preserved')
