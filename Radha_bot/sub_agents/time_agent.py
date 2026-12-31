from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from google.adk.agents.llm_agent import Agent
from google.adk.models.lite_llm import LiteLlm

_TIMEZONE_ALIASES = {
    "ist": "Asia/Kolkata",
    "india": "Asia/Kolkata",
    "est": "America/New_York",
    "edt": "America/New_York",
    "pst": "America/Los_Angeles",
    "pdt": "America/Los_Angeles",
    "cst": "America/Chicago",
    "mst": "America/Denver",
    "gmt": "UTC",
    "utc": "UTC",
    "bst": "Europe/London",
    "uk": "Europe/London",
    "london": "Europe/London",
    "jst": "Asia/Tokyo",
    "tokyo": "Asia/Tokyo",
    "dubai": "Asia/Dubai",
    "singapore": "Asia/Singapore",
    "sydney": "Australia/Sydney",
}


def get_current_time(timezone: str = "local") -> dict:
    """Return the current date, time, day of week, and timezone offset.

    Supports 'local' for the machine's local time, common abbreviations/cities
    (e.g. 'IST', 'UTC', 'London', 'Tokyo'), or any IANA timezone name
    (e.g. 'Asia/Kolkata', 'America/New_York', 'Europe/Paris').

    Args:
        timezone: Timezone name, abbreviation, or 'local'. Defaults to 'local'.

    Returns:
        A dict containing status, timezone, date, time_12h, time_24h, day, and utc_offset.
    """
    tz_input = (timezone or "local").strip()
    if tz_input.lower() == "local":
        now = datetime.now().astimezone()
        tz_label = now.tzname() or "local"
    else:
        resolved = _TIMEZONE_ALIASES.get(tz_input.lower(), tz_input)
        try:
            now = datetime.now(ZoneInfo(resolved))
            tz_label = resolved
        except ZoneInfoNotFoundError:
            return {
                "status": "error",
                "error": (
                    f"Unknown timezone '{tz_input}'. Use an IANA timezone name "
                    "like 'Asia/Kolkata', 'America/New_York', 'Europe/London', or 'UTC'."
                ),
            }

    return {
        "status": "ok",
        "timezone": tz_label,
        "date": now.strftime("%Y-%m-%d"),
        "time_12h": now.strftime("%I:%M:%S %p"),
        "time_24h": now.strftime("%H:%M:%S"),
        "day": now.strftime("%A"),
        "utc_offset": now.strftime("%z"),
    }


time_agent = Agent(
    model=LiteLlm(model="ollama_chat/llama3.2"),
    name="time_agent",
    description="Gets the current date, time, day of week, and timezone offset for any timezone.",
    instruction=(
        "You are time_agent. Use the get_current_time tool to answer questions about "
        "the current time, date, or day of week in any timezone. If the user does not "
        "specify a timezone, pass 'local'. Report the date, time, day, and timezone clearly."
    ),
    tools=[get_current_time],
)

