"""The panel's tray icon, and finding a panel that is already running."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from pathlib import Path

ICON_FILE = Path(__file__).parent.parent / "assets" / "jackpotts.ico"

_WNDPROC = ctypes.WINFUNCTYPE(ctypes.c_ssize_t, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)


class _WndClass(ctypes.Structure):
    _fields_ = [
        ("style", wintypes.UINT), ("lpfnWndProc", _WNDPROC), ("cbClsExtra", ctypes.c_int),
        ("cbWndExtra", ctypes.c_int), ("hInstance", wintypes.HINSTANCE), ("hIcon", wintypes.HICON),
        ("hCursor", wintypes.HANDLE), ("hbrBackground", wintypes.HBRUSH),
        ("lpszMenuName", wintypes.LPCWSTR), ("lpszClassName", wintypes.LPCWSTR),
    ]


class _NotifyIconData(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD), ("hWnd", wintypes.HWND), ("uID", wintypes.UINT),
        ("uFlags", wintypes.UINT), ("uCallbackMessage", wintypes.UINT), ("hIcon", wintypes.HICON),
        ("szTip", wintypes.WCHAR * 128), ("dwState", wintypes.DWORD), ("dwStateMask", wintypes.DWORD),
        ("szInfo", wintypes.WCHAR * 256), ("uTimeout", wintypes.UINT),
        ("szInfoTitle", wintypes.WCHAR * 64), ("dwInfoFlags", wintypes.DWORD),
        ("guidItem", ctypes.c_byte * 16), ("hBalloonIcon", wintypes.HICON),
    ]


_user32, _shell32 = ctypes.windll.user32, ctypes.windll.shell32
_user32.DefWindowProcW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
_user32.DefWindowProcW.restype = ctypes.c_ssize_t
_user32.CreateWindowExW.argtypes = [
    wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID]
_user32.CreateWindowExW.restype = wintypes.HWND
_user32.FindWindowW.restype = wintypes.HWND
_user32.RegisterClassW.argtypes = [ctypes.POINTER(_WndClass)]
_user32.RegisterClassW.restype = wintypes.ATOM
ctypes.windll.kernel32.GetModuleHandleW.restype = wintypes.HMODULE
_user32.LoadImageW.restype = wintypes.HANDLE
_user32.CreatePopupMenu.restype = wintypes.HMENU
_user32.DestroyMenu.argtypes = [wintypes.HMENU]
_user32.DestroyWindow.argtypes = _user32.SetForegroundWindow.argtypes = [wintypes.HWND]
_user32.AppendMenuW.argtypes = [wintypes.HMENU, wintypes.UINT, ctypes.c_size_t, wintypes.LPCWSTR]
_user32.TrackPopupMenu.argtypes = [
    wintypes.HMENU, wintypes.UINT, ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.HWND, wintypes.LPVOID]
_user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]

TRAY_CLASS = "JackPottsTray"
WM_TRAY = 0x8001  # WM_APP + 1: clicks on the tray icon
WM_SHOW_PANEL = 0x8002  # WM_APP + 2: a second launch asking this panel to come forward
_MENU_OPEN, _MENU_QUIT = 1, 2


def show_running_panel() -> bool:
    """Bring forward a panel that is already running; False when there is none."""
    hwnd = _user32.FindWindowW(TRAY_CLASS, None)
    return bool(hwnd) and bool(_user32.PostMessageW(hwnd, WM_SHOW_PANEL, 0, 0))


class TrayIcon:
    """The panel's tray icon: click to open, right-click for Open and Quit, and job notifications.

    Its hidden window lives on Tk's thread, so Tk's event loop delivers the
    clicks and the callbacks can touch Tk directly.
    """

    def __init__(self, on_open, on_quit) -> None:
        self.on_open, self.on_quit = on_open, on_quit
        self._proc = _WNDPROC(self._wndproc)  # held so ctypes doesn't free the callback
        self._taskbar_created = _user32.RegisterWindowMessageW("TaskbarCreated")
        wc = _WndClass(lpfnWndProc=self._proc, lpszClassName=TRAY_CLASS,
                       hInstance=ctypes.windll.kernel32.GetModuleHandleW(None))
        _user32.RegisterClassW(ctypes.byref(wc))
        # A plain hidden window rather than a message-only one: the tray menu
        # needs a window that can take the foreground to close on outside clicks.
        self.hwnd = _user32.CreateWindowExW(0, TRAY_CLASS, "JackPotts", 0, 0, 0, 0, 0,
                                            None, None, wc.hInstance, None)
        self.data = _NotifyIconData(cbSize=ctypes.sizeof(_NotifyIconData), hWnd=self.hwnd, uID=1,
                                    uFlags=0x1 | 0x2 | 0x4,  # NIF_MESSAGE | NIF_ICON | NIF_TIP
                                    uCallbackMessage=WM_TRAY, szTip="JackPotts")
        self.data.hIcon = _user32.LoadImageW(None, str(ICON_FILE), 1, 0, 0, 0x10 | 0x40)  # file, default size
        _shell32.Shell_NotifyIconW(0, ctypes.byref(self.data))  # NIM_ADD

    def notify(self, title: str, message: str) -> None:
        self.data.uFlags |= 0x10  # NIF_INFO
        self.data.szInfoTitle = title[:63]
        self.data.szInfo = message[:255]
        self.data.dwInfoFlags = 0x1  # NIIF_INFO
        _shell32.Shell_NotifyIconW(1, ctypes.byref(self.data))  # NIM_MODIFY
        self.data.uFlags &= ~0x10

    def close(self) -> None:
        _shell32.Shell_NotifyIconW(2, ctypes.byref(self.data))  # NIM_DELETE
        _user32.DestroyWindow(self.hwnd)

    def _menu(self) -> None:
        menu = _user32.CreatePopupMenu()
        _user32.AppendMenuW(menu, 0, _MENU_OPEN, "Open")
        _user32.AppendMenuW(menu, 0, _MENU_QUIT, "Quit panel")
        pt = wintypes.POINT()
        _user32.GetCursorPos(ctypes.byref(pt))
        _user32.SetForegroundWindow(self.hwnd)
        choice = _user32.TrackPopupMenu(menu, 0x100 | 0x2, pt.x, pt.y, 0, self.hwnd, None)  # RETURNCMD | RIGHTBUTTON
        _user32.PostMessageW(self.hwnd, 0, 0, 0)  # WM_NULL, so the menu closes properly next time
        _user32.DestroyMenu(menu)
        if choice == _MENU_OPEN:
            self.on_open()
        elif choice == _MENU_QUIT:
            self.on_quit()

    def _wndproc(self, hwnd, msg, wparam, lparam):
        if msg == WM_TRAY:
            event = lparam & 0xFFFF
            if event == 0x202:  # WM_LBUTTONUP
                self.on_open()
            elif event == 0x205:  # WM_RBUTTONUP
                self._menu()
            return 0
        if msg == WM_SHOW_PANEL:
            self.on_open()
            return 0
        if msg == self._taskbar_created:  # Explorer restarted and dropped the icon
            _shell32.Shell_NotifyIconW(0, ctypes.byref(self.data))
            return 0
        return _user32.DefWindowProcW(hwnd, msg, wparam, lparam)
