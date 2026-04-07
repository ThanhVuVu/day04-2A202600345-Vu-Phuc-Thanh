from __future__ import annotations

import logging
from typing import TypedDict, TypeAlias
from langchain_core.tools import tool

# ============================================================
# MOCK DATA – Dữ liệu giả lập hệ thống du lịch
# Lưu ý: Giá cả có logic (VD: cuối tuần đắt hơn, hạng cao hơn đắt hơn)
# Sinh viên cần đọc hiểu data để debug test cases.
# ============================================================

class FlightRecord(TypedDict):
    airline: str
    departure: str
    arrival: str
    price: int
    class_: str


class HotelRecord(TypedDict):
    name: str
    stars: int
    price_per_night: int
    area: str
    rating: float


RouteKey: TypeAlias = tuple[str, str]
FlightsDB: TypeAlias = dict[RouteKey, list[FlightRecord]]
HotelsDB: TypeAlias = dict[str, list[HotelRecord]]


FLIGHTS_DB: FlightsDB = {
    ("Hà Nội", "Đà Nẵng"): [
        {"airline": "Vietnam Airlines", "departure": "06:00", "arrival": "07:20", "price": 1_450_000, "class_": "economy"},
        {"airline": "Vietnam Airlines", "departure": "14:00", "arrival": "15:20", "price": 2_800_000, "class_": "business"},
        {"airline": "VietJet Air", "departure": "08:30", "arrival": "09:50", "price": 890_000, "class_": "economy"},
        {"airline": "Bamboo Airways", "departure": "11:00", "arrival": "12:20", "price": 1_200_000, "class_": "economy"},
    ],
    ("Hà Nội", "Phú Quốc"): [
        {"airline": "Vietnam Airlines", "departure": "07:00", "arrival": "09:15", "price": 2_100_000, "class_": "economy"},
        {"airline": "VietJet Air", "departure": "10:00", "arrival": "12:15", "price": 1_350_000, "class_": "economy"},
        {"airline": "VietJet Air", "departure": "16:00", "arrival": "18:15", "price": 1_100_000, "class_": "economy"},
    ],
    ("Hà Nội", "Hồ Chí Minh"): [
        {"airline": "Vietnam Airlines", "departure": "06:00", "arrival": "08:10", "price": 1_600_000, "class_": "economy"},
        {"airline": "VietJet Air", "departure": "07:30", "arrival": "09:40", "price": 950_000, "class_": "economy"},
        {"airline": "Bamboo Airways", "departure": "12:00", "arrival": "14:10", "price": 1_300_000, "class_": "economy"},
        {"airline": "Vietnam Airlines", "departure": "18:00", "arrival": "20:10", "price": 3_200_000, "class_": "business"},
    ],
    ("Hồ Chí Minh", "Đà Nẵng"): [
        {"airline": "Vietnam Airlines", "departure": "09:00", "arrival": "10:20", "price": 1_300_000, "class_": "economy"},
        {"airline": "VietJet Air", "departure": "13:00", "arrival": "14:20", "price": 780_000, "class_": "economy"},
    ],
    ("Hồ Chí Minh", "Phú Quốc"): [
        {"airline": "Vietnam Airlines", "departure": "08:00", "arrival": "09:00", "price": 1_100_000, "class_": "economy"},
        {"airline": "VietJet Air", "departure": "15:00", "arrival": "16:00", "price": 650_000, "class_": "economy"},
    ],
}

HOTELS_DB: HotelsDB = {
    "Đà Nẵng": [
        {"name": "Mường Thanh Luxury", "stars": 5, "price_per_night": 1_800_000, "area": "Mỹ Khê", "rating": 4.5},
        {"name": "Sala Danang Beach", "stars": 4, "price_per_night": 1_200_000, "area": "Mỹ Khê", "rating": 4.3},
        {"name": "Fivitel Danang", "stars": 3, "price_per_night": 650_000, "area": "Sơn Trà", "rating": 4.1},
        {"name": "Memory Hostel", "stars": 2, "price_per_night": 250_000, "area": "Hải Châu", "rating": 4.6},
        {"name": "Christina's Homestay", "stars": 2, "price_per_night": 350_000, "area": "An Thượng", "rating": 4.7},
    ],
    "Phú Quốc": [
        {"name": "Vinpearl Resort", "stars": 5, "price_per_night": 3_500_000, "area": "Bãi Dài", "rating": 4.4},
        {"name": "Sol by Melia", "stars": 4, "price_per_night": 1_500_000, "area": "Bãi Trường", "rating": 4.2},
        {"name": "Lahana Resort", "stars": 3, "price_per_night": 800_000, "area": "Dương Đông", "rating": 4.0},
        {"name": "9Station Hostel", "stars": 2, "price_per_night": 200_000, "area": "Dương Đông", "rating": 4.5},
    ],
    "Hồ Chí Minh": [
        {"name": "Rex Hotel", "stars": 5, "price_per_night": 2_800_000, "area": "Quận 1", "rating": 4.3},
        {"name": "Liberty Central", "stars": 4, "price_per_night": 1_400_000, "area": "Quận 1", "rating": 4.1},
        {"name": "Cochin Zen Hotel", "stars": 3, "price_per_night": 550_000, "area": "Quận 3", "rating": 4.4},
        {"name": "The Common Room", "stars": 2, "price_per_night": 180_000, "area": "Quận 1", "rating": 4.6},
    ],
}

logger = logging.getLogger(__name__)


def _fmt_vnd(amount: int) -> str:
    try:
        n = int(amount)
    except Exception:
        return f"{amount}đ"
    return f"{n:,}".replace(",", ".") + "đ"


def _normalize_city(s: str) -> str:
    return (s or "").strip()


def _parse_expenses(expenses: str) -> tuple[dict[str, int], str | None]:
    raw = (expenses or "").strip()
    if not raw:
        return {}, "Danh sách chi phí rỗng. Ví dụ đúng: 'vé máy bay:890000,khách sạn:650000'."

    items: dict[str, int] = {}
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        return {}, "Danh sách chi phí rỗng. Ví dụ đúng: 'vé máy bay:890000,khách sạn:650000'."

    for part in parts:
        if ":" not in part:
            return {}, f"Chi phí '{part}' sai định dạng. Mỗi khoản phải có dạng 'tên:số_tiền'."
        name, value = part.split(":", 1)
        name = name.strip()
        value = value.strip()
        if not name:
            return {}, f"Chi phí '{part}' sai định dạng: thiếu tên khoản chi trước dấu ':'."
        if not value:
            return {}, f"Chi phí '{part}' sai định dạng: thiếu số tiền sau dấu ':'."

        cleaned = value.replace(".", "").replace("_", "").replace("đ", "").replace("vnd", "").replace("VND", "").strip()
        if not cleaned.isdigit():
            return {}, f"Số tiền '{value}' không hợp lệ cho khoản '{name}'. Hãy nhập số (VD: 890000)."

        amount = int(cleaned)
        if amount < 0:
            return {}, f"Số tiền '{value}' không hợp lệ cho khoản '{name}' (không được âm)."
        items[name] = items.get(name, 0) + amount

    return items, None


@tool
def search_flights(origin: str, destination: str) -> str:
    """
    Tìm kiếm các chuyến bay giữa hai thành phố.
    Tham số:
    - origin: thành phố khởi hành (VD: 'Hà Nội', 'Hồ Chí Minh')
    - destination: thành phố đến (VD: 'Đà Nẵng', 'Phú Quốc')

    Trả về danh sách chuyến bay với hãng, giờ bay, giá vé.
    Nếu không tìm thấy chuyến bay, trả về thông báo không có chuyến.
    """
    try:
        origin_n = _normalize_city(origin)
        dest_n = _normalize_city(destination)
        if not origin_n or not dest_n:
            return "Thiếu thông tin: vui lòng cung cấp origin và destination (VD: 'Hà Nội', 'Đà Nẵng')."

        flights = FLIGHTS_DB.get((origin_n, dest_n))
        reversed_route = False

        if not flights:
            flights = FLIGHTS_DB.get((dest_n, origin_n))
            reversed_route = bool(flights)

        if not flights:
            return f"Không tìm thấy chuyến bay từ {origin_n} đến {dest_n}."

        lines: list[str] = []
        header = f"Chuyến bay {origin_n} → {dest_n}"
        if reversed_route:
            header += " (dữ liệu đang có theo chiều ngược, vui lòng kiểm tra lại lộ trình)"
        lines.append(header + ":")

        for i, f in enumerate(flights, start=1):
            airline = f.get("airline", "N/A")
            dep = f.get("departure", "N/A")
            arr = f.get("arrival", "N/A")
            cls = f.get("class_", "economy")
            price = f.get("price", 0)
            lines.append(f"- {i}. {airline} | {dep}–{arr} | {cls} | {_fmt_vnd(price)}")

        return "\n".join(lines)
    except Exception:
        logger.exception("search_flights failed")
        return "Có lỗi khi tìm chuyến bay. Vui lòng thử lại với tên thành phố hợp lệ."


@tool
def search_hotels(city: str, max_price_per_night: int = 99999999) -> str:
    """
    Tìm kiếm khách sạn tại một thành phố, có thể lọc theo giá tối đa mỗi đêm.
    Tham số:
    - city: tên thành phố (VD: 'Đà Nẵng', 'Phú Quốc', 'Hồ Chí Minh')
    - max_price_per_night: giá tối đa mỗi đêm (VND), mặc định không giới hạn

    Trả về danh sách khách sạn phù hợp với tên, số sao, giá, khu vực, rating.
    """
    try:
        city_n = _normalize_city(city)
        if not city_n:
            return "Thiếu thông tin: vui lòng cung cấp tên thành phố (VD: 'Đà Nẵng')."

        hotels = HOTELS_DB.get(city_n)
        if not hotels:
            return f"Không tìm thấy dữ liệu khách sạn cho '{city_n}'."

        try:
            cap = int(max_price_per_night)
        except Exception:
            cap = 99999999
        if cap < 0:
            cap = 0

        filtered = []
        for h in hotels:
            try:
                if int(h.get("price_per_night", 0)) <= cap:
                    filtered.append(h)
            except Exception:
                continue

        filtered.sort(key=lambda h: float(h.get("rating", 0) or 0), reverse=True)

        if not filtered:
            return (
                f"Không tìm thấy khách sạn tại {city_n} với giá dưới {_fmt_vnd(cap)}/đêm. "
                "Hãy thử tăng ngân sách."
            )

        lines: list[str] = [f"Khách sạn tại {city_n} (≤ {_fmt_vnd(cap)}/đêm):"]
        for i, h in enumerate(filtered, start=1):
            name = h.get("name", "N/A")
            stars = h.get("stars", "N/A")
            price = h.get("price_per_night", 0)
            area = h.get("area", "N/A")
            rating = h.get("rating", "N/A")
            lines.append(f"- {i}. {name} | {stars}⭐ | {_fmt_vnd(price)}/đêm | {area} | rating {rating}")

        return "\n".join(lines)
    except Exception:
        logger.exception("search_hotels failed")
        return "Có lỗi khi tìm khách sạn. Vui lòng thử lại với tên thành phố hợp lệ."


@tool
def calculate_budget(total_budget: int, expenses: str) -> str:
    """
    Tính toán ngân sách còn lại sau khi trừ các khoản chi phí.
    Tham số:
    - total_budget: tổng ngân sách ban đầu (VND)
    - expenses: chuỗi mô tả các khoản chi, mỗi khoản cách nhau bởi dấu phẩy,
      định dạng 'tên_khoản:số_tiền' (VD: 'vé máy bay:890000,khách sạn:650000')

    Trả về bảng chi tiết các khoản chi và số tiền còn lại.
    Nếu vượt ngân sách, cảnh báo rõ ràng số tiền thiếu.
    """
    try:
        try:
            budget = int(total_budget)
        except Exception:
            return "Ngân sách không hợp lệ. Hãy nhập số, ví dụ: total_budget=5000000."
        if budget < 0:
            return "Ngân sách không hợp lệ (không được âm)."

        items, err = _parse_expenses(expenses)
        if err:
            return f"Lỗi format chi phí: {err}"

        total = sum(items.values())
        remaining = budget - total

        lines: list[str] = ["Bảng chi phí:"]
        for name, amount in items.items():
            display = name.strip()
            if display:
                display = display[0].upper() + display[1:]
            lines.append(f"- {display}: {_fmt_vnd(amount)}")

        lines.append("---------------------")
        lines.append(f"Tổng chi: {_fmt_vnd(total)}")
        lines.append(f"Ngân sách: {_fmt_vnd(budget)}")
        lines.append(f"Còn lại: {_fmt_vnd(remaining)}")

        if remaining < 0:
            lines.append(f"Vượt ngân sách {_fmt_vnd(-remaining)}! Cần điều chỉnh.")

        return "\n".join(lines)
    except Exception:
        logger.exception("calculate_budget failed")
        return "Có lỗi khi tính ngân sách. Vui lòng kiểm tra lại input."

