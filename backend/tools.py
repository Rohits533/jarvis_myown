"""
J.A.R.V.I.S. OS Automation Tools + Ollama Tool Schemas.
All functions are synchronous and safe to call from the async pipeline.
Destructive actions require explicit confirmation via `confirm_destructive`.
"""

import os
import sys
import time
import datetime
import subprocess
import webbrowser
import platform
from pathlib import Path
from typing import Optional

import psutil

# ── Safety toggle ──────────────────────────────────────────────────────────
# Set to True to require user confirmation before destructive actions
CONFIRM_DESTRUCTIVE = True

# Track pending confirmation for destructive tool calls
_pending_confirmation: Optional[dict] = None


def set_confirm_destructive(enabled: bool) -> None:
    global CONFIRM_DESTRUCTIVE
    CONFIRM_DESTRUCTIVE = enabled


def get_pending_confirmation() -> Optional[dict]:
    return _pending_confirmation


def clear_pending_confirmation() -> None:
    global _pending_confirmation
    _pending_confirmation = None


# ── System info ────────────────────────────────────────────────────────────

def get_system_stats() -> dict:
    """Return CPU, RAM, and battery telemetry."""
    cpu_percent = psutil.cpu_percent(interval=0.1)
    mem = psutil.virtual_memory()
    battery = psutil.sensors_battery()

    result = {
        "cpu_percent": round(cpu_percent, 1),
        "ram_percent": round(mem.percent, 1),
        "ram_used_gb": round(mem.used / (1024 ** 3), 2),
        "ram_total_gb": round(mem.total / (1024 ** 3), 2),
        "battery_percent": round(battery.percent, 1) if battery else None,
        "battery_plugged": battery.power_plugged if battery else None,
    }
    return result


def get_time_date() -> dict:
    """Return current local time and date."""
    now = datetime.datetime.now()
    return {
        "time": now.strftime("%I:%M %p"),
        "date": now.strftime("%A, %B %d, %Y"),
        "timestamp": now.isoformat(),
    }


# ── Application / website launching ────────────────────────────────────────

def open_application(app_name: str) -> dict:
    """Launch a desktop application by name (platform-aware)."""
    app_name_lower = app_name.lower().strip()
    system = platform.system()

    # Common app mappings
    app_map = {
        "notepad": "notepad.exe" if system == "Windows" else "gedit",
        "calculator": "calc.exe" if system == "Windows" else "gnome-calculator",
        "terminal": "cmd.exe" if system == "Windows" else "gnome-terminal",
        "file explorer": "explorer.exe" if system == "Windows" else "nautilus",
        "browser": "start" if system == "Windows" else "xdg-open",
        "chrome": "chrome" if system == "Windows" else "google-chrome",
        "firefox": "firefox",
        "vscode": "code",
        "spotify": "spotify",
    }

    cmd = app_map.get(app_name_lower, app_name)
    try:
        if system == "Windows":
            subprocess.Popen(cmd, shell=True)
        elif system == "Darwin":
            subprocess.Popen(["open", "-a", cmd])
        else:
            subprocess.Popen([cmd])
        return {"success": True, "message": f"Launched {app_name}"}
    except Exception as e:
        return {"success": False, "message": f"Failed to launch {app_name}: {str(e)}"}


def open_website(url: str) -> dict:
    """Open a URL in the default browser."""
    if not url.startswith(("http://", "https://")):
        url = "https://" + url
    try:
        webbrowser.open(url)
        return {"success": True, "message": f"Opened {url}"}
    except Exception as e:
        return {"success": False, "message": f"Failed to open URL: {str(e)}"}


# ── Volume control ─────────────────────────────────────────────────────────

def set_volume(level: int) -> dict:
    """Set system volume to a percentage (0-100)."""
    level = max(0, min(100, int(level)))
    system = platform.system()

    try:
        if system == "Windows":
            # Use nircmd if available, otherwise PowerShell
            ps_cmd = (
                f"$obj = New-Object -ComObject WScript.Shell; "
                f"1..50 | ForEach-Object {{ $obj.SendKeys([char]174) }}; "
                f"1..{level // 2} | ForEach-Object {{ $obj.SendKeys([char]175) }}"
            )
            subprocess.run(
                ["powershell", "-Command", ps_cmd],
                capture_output=True,
                timeout=5,
            )
        elif system == "Darwin":
            subprocess.run(
                ["osascript", "-e", f"set volume output volume {level}"],
                capture_output=True,
                timeout=5,
            )
        else:
            # Linux: try amixer or pactl
            try:
                subprocess.run(
                    ["amixer", "-D", "pulse", "sset", "Master", f"{level}%"],
                    capture_output=True,
                    timeout=5,
                )
            except FileNotFoundError:
                subprocess.run(
                    ["pactl", "set-sink-volume", "@DEFAULT_SINK@", f"{level}%"],
                    capture_output=True,
                    timeout=5,
                )
        return {"success": True, "message": f"Volume set to {level}%"}
    except Exception as e:
        return {"success": False, "message": f"Volume control failed: {str(e)}"}


def mute_volume() -> dict:
    """Toggle mute on the system volume."""
    system = platform.system()
    try:
        if system == "Windows":
            subprocess.run(
                ["powershell", "-Command",
                 "(New-Object -ComObject WScript.Shell).SendKeys([char]173)"],
                capture_output=True,
                timeout=5,
            )
        elif system == "Darwin":
            subprocess.run(
                ["osascript", "-e", "set volume output muted not (output muted of (get volume settings))"],
                capture_output=True,
                timeout=5,
            )
        else:
            subprocess.run(
                ["amixer", "-D", "pulse", "sset", "Master", "toggle"],
                capture_output=True,
                timeout=5,
            )
        return {"success": True, "message": "Volume muted/unmuted"}
    except Exception as e:
        return {"success": False, "message": f"Mute failed: {str(e)}"}


# ── Screenshot ─────────────────────────────────────────────────────────────

def take_screenshot() -> dict:
    """Capture the screen and save to Desktop."""
    try:
        from PIL import ImageGrab
    except ImportError:
        return {"success": False, "message": "PIL/Pillow not installed. Run: pip install pillow"}

    desktop = Path.home() / "Desktop"
    desktop.mkdir(exist_ok=True)
    filename = desktop / f"jarvis_screenshot_{int(time.time())}.png"

    try:
        img = ImageGrab.grab()
        img.save(filename)
        return {"success": True, "message": f"Screenshot saved to {filename}", "path": str(filename)}
    except Exception as e:
        return {"success": False, "message": f"Screenshot failed: {str(e)}"}


# ── Local file search ──────────────────────────────────────────────────────

def search_local_files(query: str, max_results: int = 10) -> dict:
    """Search the user's home directory for files matching a query."""
    if not query or len(query) < 2:
        return {"success": False, "message": "Query too short", "results": []}

    home = Path.home()
    results = []
    query_lower = query.lower()

    # Limit search depth to avoid scanning the entire filesystem
    skip_dirs = {"node_modules", ".git", "__pycache__", "AppData", "Library", ".cache"}

    try:
        for root, dirs, files in os.walk(home):
            dirs[:] = [d for d in dirs if d not in skip_dirs and not d.startswith(".")]
            # Limit depth
            if root.count(os.sep) - str(home).count(os.sep) > 3:
                dirs[:] = []
                continue
            for fname in files:
                if query_lower in fname.lower():
                    results.append({
                        "name": fname,
                        "path": os.path.join(root, fname),
                        "size_kb": round(os.path.getsize(os.path.join(root, fname)) / 1024, 1),
                    })
                    if len(results) >= max_results:
                        return {"success": True, "results": results, "count": len(results)}
    except PermissionError:
        pass

    return {"success": True, "results": results, "count": len(results)}


# ── Destructive action helper ──────────────────────────────────────────────

def request_destructive_action(action: str, detail: str) -> dict:
    """Queue a destructive action for user confirmation."""
    global _pending_confirmation
    if CONFIRM_DESTRUCTIVE:
        _pending_confirmation = {"action": action, "detail": detail}
        return {
            "success": False,
            "needs_confirmation": True,
            "message": f"Confirmation required for: {detail}. Say 'confirm' to proceed or 'cancel' to abort.",
        }
    return {"success": True, "message": f"Executing: {detail}"}


# ── Ollama Tool Schemas ────────────────────────────────────────────────────
# These are passed to Ollama's /api/chat endpoint in the `tools` field.

OLLAMA_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_system_stats",
            "description": "Get current CPU usage, RAM usage, and battery status of the computer.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_time_date",
            "description": "Get the current local time and date.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "open_application",
            "description": "Open a desktop application by name. Examples: notepad, calculator, terminal, browser, chrome, firefox, vscode, spotify.",
            "parameters": {
                "type": "object",
                "properties": {
                    "app_name": {
                        "type": "string",
                        "description": "Name of the application to launch",
                    }
                },
                "required": ["app_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "open_website",
            "description": "Open a website URL in the default browser.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "The URL to open, e.g. https://google.com",
                    }
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_volume",
            "description": "Set the system volume to a specific percentage (0-100).",
            "parameters": {
                "type": "object",
                "properties": {
                    "level": {
                        "type": "integer",
                        "description": "Volume level from 0 to 100",
                        "minimum": 0,
                        "maximum": 100,
                    }
                },
                "required": ["level"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "mute_volume",
            "description": "Mute or unmute the system volume.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "take_screenshot",
            "description": "Take a screenshot of the entire screen and save it to the Desktop.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_local_files",
            "description": "Search the user's home directory for files matching a query string.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Filename substring to search for",
                    }
                },
                "required": ["query"],
            },
        },
    },
]

# Map tool names to Python callables for execution
TOOL_MAP = {
    "get_system_stats": get_system_stats,
    "get_time_date": get_time_date,
    "open_application": open_application,
    "open_website": open_website,
    "set_volume": set_volume,
    "mute_volume": mute_volume,
    "take_screenshot": take_screenshot,
    "search_local_files": search_local_files,
}