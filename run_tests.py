import json
import os
import sys
from pathlib import Path


def main() -> int:
    if sys.stdout and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    root = Path(__file__).resolve().parent
    tests_path = root / "agent_test_queries.json"
    if not tests_path.exists():
        print(f"Không tìm thấy file: {tests_path}")
        return 1

    with tests_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    tests = data.get("tests", [])
    if not isinstance(tests, list) or not tests:
        print("File JSON không có 'tests' hợp lệ.")
        return 1

    # Import after reading JSON so errors are clearer
    from lab4_agent.agent import graph, logger  # noqa: WPS433

    print(f"Loaded {len(tests)} tests from {tests_path.name}")
    print("=" * 60)

    for i, t in enumerate(tests, start=1):
        test_id = (t or {}).get("id", f"test_{i}")
        user_query = (t or {}).get("user_query", "")
        if not isinstance(user_query, str) or not user_query.strip():
            print(f"[{test_id}] SKIP: user_query rỗng/không hợp lệ")
            continue

        logger.info("=== TEST START %s ===", test_id)
        print(f"\n[{test_id}] USER: {user_query}")
        try:
            result = graph.invoke({"messages": [("human", user_query)]})
            final = result["messages"][-1]
            answer = getattr(final, "content", "")
        except Exception:
            logger.exception("Test failed: %s", test_id)
            print(f"[{test_id}] ERROR: chạy graph.invoke thất bại (xem travelbuddy.log)")
            logger.info("=== TEST END %s | status=error ===", test_id)
            continue

        print(f"[{test_id}] ASSISTANT:\n{answer}")
        logger.info("=== TEST END %s | status=ok ===", test_id)

    print("\nDone. Logs saved to:", os.path.join("lab4_agent", "travelbuddy.log"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

