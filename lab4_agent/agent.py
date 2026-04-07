import os
import logging
from typing import Any, Optional, Sequence
from typing import Annotated
from uuid import uuid4
import re
import json
import sys

from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, ToolMessage
try:
    # When run as a module: `python -m lab4_agent.agent ...`
    from lab4_agent.tools import search_flights, search_hotels, calculate_budget
except Exception:
    # When run as a script: `python lab4_agent/agent.py ...`
    from tools import search_flights, search_hotels, calculate_budget
from dotenv import load_dotenv

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    filename=os.path.join(os.path.dirname(__file__), "travelbuddy.log"),
    encoding="utf-8",
)
logger = logging.getLogger("travelbuddy")

# Reduce noisy third-party logs (httpx, etc.)
for _name in ("httpx", "httpcore", "openai", "langchain", "langchain_openai"):
    logging.getLogger(_name).setLevel(logging.WARNING)

load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), ".env"))

api_key = os.getenv("NVIDIA_API_KEY")
base_url = os.getenv("NVIDIA_BASE_URL")

if api_key and not os.getenv("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = api_key
if base_url and not os.getenv("OPENAI_BASE_URL"):
    os.environ["OPENAI_BASE_URL"] = base_url

# 1. Đọc System Prompt
with open(os.path.join(os.path.dirname(__file__), "system_prompt.txt"), "r", encoding="utf-8") as f:
    SYSTEM_PROMPT = f.read()

# 2. Khai báo State
class AgentState(TypedDict):
    messages: Annotated[list[Any], add_messages]

# 3. Khởi tạo LLM và Tools
tools_list = [search_flights, search_hotels, calculate_budget]
llm = ChatOpenAI(
    model="openai/gpt-oss-20b",
    temperature=0.9,
    api_key=api_key,
    base_url=base_url,
)
llm_with_tools = llm.bind_tools(tools_list)

_AUTO_CHAIN_MARKER = "AUTO_CHAIN_DONE"

def _extract_trip_params(text: str) -> tuple[str | None, str | None, int | None, int | None]:
    """Best-effort parse: origin, destination, nights, budget_vnd."""
    t = (text or "").strip()
    if not t:
        return None, None, None, None

    # Known cities in our mock DB
    cities = {"Hà Nội", "Đà Nẵng", "Phú Quốc", "Hồ Chí Minh"}
    found = [c for c in cities if c in t]

    origin: Optional[str] = None
    destination: Optional[str] = None
    if len(found) >= 2:
        # Heuristic: if "ở X" exists, treat X as origin
        for c in found:
            if re.search(rf"\bở\s+{re.escape(c)}\b", t, flags=re.IGNORECASE):
                origin = c
                break
        # Destination: look for "đi X" or "đến X"
        for c in found:
            if re.search(rf"\b(đi|đến)\s+{re.escape(c)}\b", t, flags=re.IGNORECASE):
                destination = c
                break
        # Fallback: pick first as origin, second as destination
        if not origin:
            origin = found[0]
        if not destination:
            destination = found[1]

    nights: Optional[int] = None
    m_n = re.search(r"(\d+)\s*đêm", t, flags=re.IGNORECASE)
    if m_n:
        try:
            nights = int(m_n.group(1))
        except Exception:
            nights = None

    budget_vnd: Optional[int] = None
    # "budget 5 triệu" / "5tr" / "5.000.000"
    m_trieu = re.search(r"(\d+(?:[.,]\d+)?)\s*(triệu|tr)\b", t, flags=re.IGNORECASE)
    if m_trieu:
        try:
            val = float(m_trieu.group(1).replace(",", "."))
            budget_vnd = int(val * 1_000_000)
        except Exception:
            budget_vnd = None
    else:
        m_vnd = re.search(r"(\d[\d._]{4,})", t)
        if m_vnd:
            try:
                budget_vnd = int(m_vnd.group(1).replace(".", "").replace("_", ""))
            except Exception:
                budget_vnd = None

    return origin, destination, nights, budget_vnd


def _parse_first_price_per_night(hotels_text: str) -> Optional[int]:
    # expects "... | 350.000đ/đêm | ..."
    m = re.search(r"\|\s*([\d.]+)đ/đêm", hotels_text)
    if not m:
        return None
    try:
        return int(m.group(1).replace(".", ""))
    except Exception:
        return None


def _parse_min_flight_price(flights_text: str) -> Optional[int]:
    prices = re.findall(r"(\d[\d.]+)đ", flights_text)
    best = None
    for p in prices:
        try:
            v = int(p.replace(".", ""))
        except Exception:
            continue
        best = v if best is None else min(best, v)
    return best


def _maybe_auto_chain(messages: list[Any]) -> list[Any]:
    """If the user already gave enough info, run tools deterministically (incl. calculate_budget)."""
    if not messages:
        return messages

    # Don't repeat if we've already auto-chained in this turn
    for m in messages:
        if isinstance(m, SystemMessage) and _AUTO_CHAIN_MARKER in (getattr(m, "content", "") or ""):
            return messages

    last = messages[-1]
    last_text = getattr(last, "content", None)
    if not isinstance(last_text, str):
        return messages

    origin, destination, nights, budget_vnd = _extract_trip_params(last_text)
    if not (origin and destination and nights and budget_vnd):
        return messages

    logger.info(
        "AUTO_CHAIN start | route=%s->%s nights=%s budget=%s",
        origin,
        destination,
        nights,
        budget_vnd,
    )

    flights = search_flights.invoke({"origin": origin, "destination": destination})
    flight_best = _parse_min_flight_price(flights)
    if flight_best is None:
        flight_best = 0
    logger.info("MULTI_STEP step=search_flights | best_price=%s", flight_best)

    # Allocate 50% budget to hotels by default (can be refined by LLM later)
    hotel_budget_total = int(budget_vnd * 0.5)
    max_per_night = max(0, hotel_budget_total // max(1, nights))
    hotels = search_hotels.invoke({"city": destination, "max_price_per_night": max_per_night})
    per_night = _parse_first_price_per_night(hotels) or 0
    hotel_total = per_night * nights
    logger.info(
        "MULTI_STEP step=search_hotels | cap=%s chosen_per_night=%s hotel_total=%s",
        max_per_night,
        per_night,
        hotel_total,
    )

    expenses = f"vé bay:{flight_best},khách sạn:{hotel_total}"
    budget_table = calculate_budget.invoke({"total_budget": budget_vnd, "expenses": expenses})
    remaining = budget_vnd - (flight_best + hotel_total)
    logger.info("MULTI_STEP step=calculate_budget | remaining=%s", remaining)

    logger.info(
        "AUTO_CHAIN ok | flight_best=%s max_per_night=%s per_night=%s hotel_total=%s",
        flight_best,
        max_per_night,
        per_night,
        hotel_total,
    )
    logger.info("MULTI_STEP chain=search_flights->search_hotels->calculate_budget status=success")

    # Inject a compact summary so the LLM can answer consistently,
    # without bloating logs with full tool outputs.
    injected = SystemMessage(
        content=(
            f"[{_AUTO_CHAIN_MARKER}]\n"
            f"Tóm tắt tool chain:\n"
            f"- route: {origin}->{destination}, nights={nights}, budget={budget_vnd}\n"
            f"- flight_best: {flight_best}\n"
            f"- hotel_cap_per_night: {max_per_night}, chosen_per_night: {per_night}, hotel_total: {hotel_total}\n"
            f"- expenses: {expenses}\n"
            f"- remaining: {remaining}\n"
            f"(Giả định: phân bổ 50% ngân sách cho khách sạn.)"
        )
    )
    return [messages[0], injected] + messages[1:]


def _short(s: Any, max_len: int = 300) -> str:
    text = "" if s is None else str(s)
    text = " ".join(text.split())
    return text if len(text) <= max_len else text[: max_len - 1] + "…"


# 4. Agent Node
def agent_node(state: AgentState) -> dict[str, list[Any]]:
    try:
        messages = state.get("messages", [])
    except Exception:
        messages = []

    if not messages:
        messages = [SystemMessage(content=SYSTEM_PROMPT)]
    elif not isinstance(messages[0], SystemMessage):
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages

    # Deterministic tool chaining for "trip plan" queries (ensures calculate_budget runs).
    messages = _maybe_auto_chain(messages)

    # Keep agent node logs minimal (no full message dumps)
    last = messages[-1] if messages else None
    last_role = getattr(last, "type", last.__class__.__name__ if last else None)
    last_content = _short(getattr(last, "content", None), 160)
    logger.info("Node=agent | messages=%s | last_role=%s | last=%s", len(messages), last_role, last_content)

    try:
        response = llm_with_tools.invoke(messages)
    except Exception:
        logger.exception("LLM invoke failed")
        return {"messages": [SystemMessage(content="Xin lỗi, mình gặp lỗi khi xử lý yêu cầu. Bạn thử lại giúp mình nhé.")]}

    # === LOGGING ===
    tool_calls = getattr(response, "tool_calls", None)
    if tool_calls:
        names = [tc.get("name") for tc in tool_calls if isinstance(tc, dict)]
        logger.info("Tool calls: %s", names)
    else:
        logger.info("Assistant reply (no tool) | content=%s", _short(getattr(response, "content", ""), 240))

    return {"messages": [response]}


def tools_logger_node(state: AgentState) -> dict[str, list[Any]]:
    """Log tool outputs produced by ToolNode, then pass through."""
    try:
        messages = state.get("messages", [])
    except Exception:
        messages = []

    tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
    if tool_msgs:
        tm = tool_msgs[-1]
        logger.info("Tool result | name=%s | preview=%s", getattr(tm, "name", None), _short(getattr(tm, "content", ""), 240))

    return {"messages": []}


# 5. Xây dựng Graph
builder = StateGraph(AgentState)
builder.add_node("agent", agent_node)

tool_node = ToolNode(tools_list)
builder.add_node("tools", tool_node)
builder.add_node("tools_logger", tools_logger_node)

# TODO: Sinh viên khai báo edges
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", tools_condition)
builder.add_edge("tools", "tools_logger")
builder.add_edge("tools_logger", "agent")

graph = builder.compile()

def _run_from_json(json_path: str) -> int:
    path = os.path.abspath(json_path)
    if not os.path.exists(path):
        print(f"Không tìm thấy file JSON: {path}")
        return 1

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    tests = data.get("tests", [])
    if not isinstance(tests, list) or not tests:
        print("File JSON không có 'tests' hợp lệ.")
        return 1

    print("=" * 60)
    print("TravelBuddy – Batch mode (JSON)")
    print(f"Input: {path}")
    print("=" * 60)

    for i, t in enumerate(tests, start=1):
        test_id = (t or {}).get("id", f"test_{i}")
        user_input = (t or {}).get("user_query", "")
        if not isinstance(user_input, str) or not user_input.strip():
            logger.info("=== TEST SKIP %s (empty query) ===", test_id)
            continue

        logger.info("=== TEST START %s | user=%s ===", test_id, _short(user_input, 500))
        print(f"\n[{test_id}] Bạn: {user_input}")
        print("\nTravelBuddy đang suy nghĩ...")

        try:
            result = graph.invoke({"messages": [("human", user_input)]})
            final = result["messages"][-1]
            print(f"\n[{test_id}] TravelBuddy: {final.content}")
            logger.info("=== TEST END %s | final=%s ===", test_id, _short(getattr(final, "content", ""), 800))
        except Exception:
            logger.exception("Test failed: %s", test_id)
            print(f"\n[{test_id}] ERROR: chạy thất bại (xem travelbuddy.log)")
            logger.info("=== TEST END %s | status=error ===", test_id)

    return 0


# 6. Chat loop
if __name__ == "__main__":
    if sys.stdout and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    # Batch mode: python lab4_agent/agent.py agent_test_queries.json
    if len(sys.argv) >= 2 and sys.argv[1].lower().endswith(".json"):
        raise SystemExit(_run_from_json(sys.argv[1]))
    print("=" * 60)
    print("TravelBuddy – Trợ lý Du lịch Thông minh")
    print("Gõ 'quit' để thoát")
    print("=" * 60)

    while True:
        user_input = input("\nBạn: ").strip()
        if user_input.lower() in ("quit", "exit", "q"):
            break

        turn_id = uuid4().hex[:8]
        logger.info("=== TURN START %s | user=%s ===", turn_id, _short(user_input, 500))
        print("\nTravelBuddy đang suy nghĩ...")
        result = graph.invoke({"messages": [("human", user_input)]})
        final = result["messages"][-1]
        print(f"\nTravelBuddy: {final.content}")
        logger.info("=== TURN END %s | final=%s ===", turn_id, _short(getattr(final, "content", ""), 800))

# --- KẾT THÚC CODE agent.py ---