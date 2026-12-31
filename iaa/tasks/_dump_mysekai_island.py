import shutil
import subprocess
import time
from collections.abc import Callable
from contextlib import suppress
from math import isfinite
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory
from time import monotonic
from typing import TYPE_CHECKING, Literal, cast
from uuid import uuid4

import cv2
from cv2.typing import MatLike
from kotonebot import device, sleep, task
from kotonebot.backend.context import vars
from kotonebot.errors import CapabilityNotSupportedError, UserFriendlyError

from ..game_ui.sekai import Camera, Joystick

if TYPE_CHECKING:
    from adbutils import AdbDevice
    from kotonebot.backend.context.context import ContextDevice
    from kotonebot.client.device import AndroidDevice

_FRAME_SIZE = (1280, 720)
_CRUISE_ANGLES = (0.0, 90.0, 180.0, 270.0)
_LEG_DURATION_SEC = 4.0
_MIN_INTERVAL_SEC = 0.1
_MAX_OUTPUT_FRAMES = 2000
_FFMPEG_TIMEOUT_SEC = 120


def _validate_scene_diff(min_scene_diff: float) -> None:
    if not isfinite(min_scene_diff) or min_scene_diff < 0:
        raise ValueError('min_scene_diff 必须为有限非负数。')


def should_save_frame(
    prev_frame: MatLike | None,
    curr_frame: MatLike,
    min_scene_diff: float = 3.0,
) -> bool:
    _validate_scene_diff(min_scene_diff)
    if curr_frame.size == 0:
        return False
    if (
        prev_frame is None
        or prev_frame.shape != curr_frame.shape
        or prev_frame.dtype != curr_frame.dtype
    ):
        return True
    return float(cv2.absdiff(prev_frame, curr_frame).mean()) >= min_scene_diff


def resolve_adb_device(
    android_device: 'AndroidDevice | ContextDevice',
) -> 'AdbDevice | None':
    for path in ((), ('commands',), ('screenshotable',), ('input', 'touch_driver')):
        backend = android_device
        try:
            for name in path:
                backend = getattr(backend, name, None)
        except CapabilityNotSupportedError:
            continue

        for name in ('adb_connection', 'adb', '_adb'):
            connection = getattr(backend, name, None)
            if connection is not None:
                return cast('AdbDevice', connection)
    return None


def _cruise(
    joystick: Joystick,
    interval_sec: float,
    capture: Callable[[], None] | None = None,
) -> None:
    next_capture = monotonic()
    try:
        for angle in _CRUISE_ANGLES:
            joystick.steer(angle)
            deadline = monotonic() + _LEG_DURATION_SEC
            while capture is not None and next_capture < deadline:
                sleep(max(0.0, next_capture - monotonic()))
                if monotonic() >= deadline:
                    break
                capture()
                next_capture = max(next_capture + interval_sec, monotonic())
            sleep(max(0.0, deadline - monotonic()))
    except BaseException:
        with suppress(BaseException):
            joystick.stop()
        raise
    else:
        joystick.stop()


def _capture_screenshots(
    joystick: Joystick,
    output_dir: Path,
    prefix: str,
    interval_sec: float,
    min_scene_diff: float,
) -> None:
    prev_frame: MatLike | None = None
    index = 0

    def capture() -> None:
        nonlocal prev_frame, index
        frame = device.screenshot()
        if frame.size == 0:
            return
        if frame.shape[:2] != (_FRAME_SIZE[1], _FRAME_SIZE[0]):
            frame = cv2.resize(frame, _FRAME_SIZE, interpolation=cv2.INTER_AREA)
        if should_save_frame(prev_frame, frame, min_scene_diff):
            path = output_dir / f'{prefix}-{index:05d}.png'
            encoded, png = cv2.imencode('.png', frame)
            if not encoded:
                raise OSError(f'无法编码截图 {path}')
            path.write_bytes(png.tobytes())
            prev_frame = frame.copy()
            index += 1

    _cruise(joystick, interval_sec, capture)


def _parse_screenrecord_pid(output: str) -> str | None:
    candidate = output.strip().lstrip('0')
    return candidate if candidate.isascii() and candidate.isdecimal() else None


def _screenrecord_is_running(adb: 'AdbDevice', pid: str, *, timeout: float) -> bool:
    pids = cast(str, adb.shell('pidof screenrecord', timeout=timeout)).split()
    return pid in pids


def _wait_for_screenrecord(
    adb: 'AdbDevice', pid: str, *, running: bool, timeout: float
) -> bool:
    deadline = monotonic() + timeout
    while (remaining := deadline - monotonic()) > 0:
        if _screenrecord_is_running(adb, pid, timeout=remaining) == running:
            return True
        time.sleep(min(0.1, max(0.0, deadline - monotonic())))
    return False


def _wait_for_owned_screenrecord_pid(
    adb: 'AdbDevice', pid: str | None, remote_path: str, remote_pid: str
) -> str | None:
    deadline = monotonic() + 2.0
    while (remaining := deadline - monotonic()) > 0:
        if pid is None:
            output = cast(
                str, adb.shell(f'cat {remote_pid} 2>/dev/null', timeout=remaining)
            )
            pid = _parse_screenrecord_pid(output)
            if pid is not None:
                continue
        elif _screenrecord_is_running(adb, pid, timeout=remaining):
            remaining = deadline - monotonic()
            if remaining <= 0:
                break
            cmdline = cast(
                str,
                adb.shell(f'cat /proc/{pid}/cmdline 2>/dev/null', timeout=remaining),
            )
            if remote_path in cmdline.replace('\0', ' ').split():
                return pid
        time.sleep(min(0.1, max(0.0, deadline - monotonic())))
    return None


def _finish_screenrecord(
    adb: 'AdbDevice',
    pid: str | None,
    remote_path: str,
    remote_pid: str,
    local_path: Path | None,
) -> None:
    remove_recording = f'rm -f {remote_path} {remote_pid}'
    try:
        pid = _wait_for_owned_screenrecord_pid(adb, pid, remote_path, remote_pid)
        if pid is not None:
            adb.shell(f'kill -INT {pid}', timeout=2)
            if not _wait_for_screenrecord(adb, pid, running=False, timeout=10):
                raise UserFriendlyError(
                    '等待 Android 录屏结束超时，请切回 screenshot 模式。'
                )

        if local_path is not None:
            if pid is None:
                raise UserFriendlyError(
                    '无法确认 Android 录屏进程的归属与封口状态，请切回 screenshot 模式。'
                )
            if not adb.sync.exists(remote_path):
                raise UserFriendlyError(
                    'Android 未生成录屏文件，请切回 screenshot 模式。'
                )
            adb.sync.pull(remote_path, str(local_path))
    except BaseException:
        with suppress(BaseException):
            adb.shell(remove_recording, timeout=10)
        raise
    else:
        adb.shell(remove_recording, timeout=10)


def _extract_frames(
    ffmpeg: str, video_path: Path, output_pattern: Path, interval_sec: float
) -> None:
    width, height = _FRAME_SIZE
    command = [
        ffmpeg,
        '-nostdin',
        '-hide_banner',
        '-loglevel',
        'error',
        '-i',
        str(video_path),
        '-vf',
        f'fps={1 / interval_sec},scale={width}:{height}',
        '-frames:v',
        str(_MAX_OUTPUT_FRAMES),
        str(output_pattern),
    ]
    process = subprocess.Popen(command)
    try:
        deadline = monotonic() + _FFMPEG_TIMEOUT_SEC
        while True:
            if vars.flow.is_interrupted:
                raise KeyboardInterrupt('User requested interrupt.')
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(command, _FFMPEG_TIMEOUT_SEC)
            try:
                returncode = process.wait(timeout=min(0.2, remaining))
            except subprocess.TimeoutExpired:
                continue
            break

        if returncode != 0:
            raise subprocess.CalledProcessError(returncode, command)
    except BaseException:
        with suppress(BaseException):
            try:
                if process.poll() is None:
                    process.kill()
            finally:
                process.wait(timeout=5)
        raise


def _capture_screenrecord(
    joystick: Joystick,
    adb: 'AdbDevice',
    ffmpeg: str,
    output_dir: Path,
    prefix: str,
    interval_sec: float,
) -> None:
    remote_path = f'/sdcard/iaa-island-{prefix}.mp4'
    remote_pid = f'/sdcard/iaa-island-{prefix}.pid'
    with TemporaryDirectory(ignore_cleanup_errors=True) as temp_dir:
        local_path = Path(temp_dir) / 'island.mp4'
        pid: str | None = None
        try:
            command = (
                f'screenrecord {remote_path} </dev/null >/dev/null 2>&1 & '
                f'pid=$!; echo $pid > {remote_pid}; echo $pid'
            )
            pid = _parse_screenrecord_pid(cast(str, adb.shell(command, timeout=10)))
            if pid is None:
                raise UserFriendlyError(
                    '无法启动 Android 录屏，请切回 screenshot 模式。'
                )
            if not _wait_for_screenrecord(adb, pid, running=True, timeout=2):
                raise UserFriendlyError(
                    'Android 录屏进程未启动，请切回 screenshot 模式。'
                )
            _cruise(joystick, interval_sec)
        except BaseException:
            with suppress(BaseException):
                _finish_screenrecord(adb, pid, remote_path, remote_pid, None)
            raise
        else:
            _finish_screenrecord(adb, pid, remote_path, remote_pid, local_path)

        _extract_frames(
            ffmpeg, local_path, output_dir / f'{prefix}-%05d.png', interval_sec
        )


@task('单岛样本采集', screenshot_mode='manual')
def dump_mysekai_island(
    weather: str = 'sunny',
    mode: Literal['screenshot', 'screenrecord'] = 'screenshot',
    interval_sec: float = 0.5,
    min_scene_diff: float = 3.0,
    pullback_px: int = 0,
    enter_mysekai: bool = False,
    enter_first_meadow: bool = False,
) -> None:
    if (
        not weather
        or weather != weather.strip(' .')
        or any(char in '<>:"/\\|?*%' or ord(char) < 32 for char in weather)
        or PureWindowsPath(weather).is_reserved()
    ):
        raise ValueError('weather 必须是合法的 Windows 目录名，且不能包含百分号。')
    if not isfinite(interval_sec) or interval_sec < _MIN_INTERVAL_SEC:
        raise ValueError(
            f'interval_sec 必须为有限数，且至少为 {_MIN_INTERVAL_SEC} 秒。'
        )
    _validate_scene_diff(min_scene_diff)
    if mode not in ('screenshot', 'screenrecord'):
        raise ValueError('mode 必须为 screenshot 或 screenrecord。')

    adb = ffmpeg = None
    if mode == 'screenrecord':
        try:
            android_device = device.of_android()
        except ValueError:
            android_device = None
        if android_device is not None:
            adb = resolve_adb_device(android_device)
        if adb is None:
            raise UserFriendlyError(
                '当前设备没有可用的 ADB 连接，请切回 screenshot 模式。'
            )
        ffmpeg = shutil.which('ffmpeg')
        if ffmpeg is None:
            raise UserFriendlyError(
                '找不到 ffmpeg，请安装 ffmpeg 或切回 screenshot 模式。'
            )

    if enter_first_meadow:
        from .mysekai._fragments import go_to_first_meadow

        go_to_first_meadow()
    elif enter_mysekai:
        from .mysekai._fragments import go_to_mysekai

        go_to_mysekai()

    output_dir = Path('dumps/mysekai_island') / weather
    prefix = uuid4().hex
    with Joystick() as joy:
        device.scaler
        Camera().reset_to_top_down(pullback_px=pullback_px)
        output_dir.mkdir(parents=True, exist_ok=True)
        if adb is not None and ffmpeg is not None:
            _capture_screenrecord(joy, adb, ffmpeg, output_dir, prefix, interval_sec)
        else:
            _capture_screenshots(joy, output_dir, prefix, interval_sec, min_scene_diff)
