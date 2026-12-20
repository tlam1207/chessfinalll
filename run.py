"""Điểm khởi chạy web server cho Hệ thống Nhận diện Quân cờ & Kiểm tra Nước đi Hợp lệ."""

import uvicorn


if __name__ == "__main__":
    uvicorn.run("src.app:app", host="127.0.0.1", port=8000, reload=True)
