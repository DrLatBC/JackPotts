"""Desktop control panel for learning runs and the stream.

Each job runs as its own windowless process, so closing this window never stops one;
reopening it picks the jobs back up from their status files.

Launch with the repo's .venv pythonw (no console):
    .venv\\Scripts\\pythonw.exe -m balatro_bot.gui

``app`` is the window (header, tabs, compact view, refresh loop) and ``main``;
``train_tab`` and ``stream_tab`` are the two tabs; ``tray`` the tray icon;
``widgets`` the tooltip, chart and stat cards; ``theme`` the colours and scale;
``settings`` the saved choices.
"""
