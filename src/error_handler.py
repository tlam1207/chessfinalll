"""Hệ thống phân loại, ghi nhận cảnh báo và xuất báo cáo lỗi chi tiết."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


@dataclass
class DiagnosticItem:
    code: str
    severity: str  # "error" | "warning" | "info"
    title: str
    message: str
    square: str | None = None
    suggestion: str | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "title": self.title,
            "message": self.message,
            "square": self.square,
            "suggestion": self.suggestion,
            "details": self.details,
        }


@dataclass
class ErrorReport:
    items: list[DiagnosticItem] = field(default_factory=list)
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def add(
        self,
        code: str,
        severity: str,
        title: str,
        message: str,
        square: str | None = None,
        suggestion: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        self.items.append(
            DiagnosticItem(
                code=code,
                severity=severity,
                title=title,
                message=message,
                square=square,
                suggestion=suggestion,
                details=details or {},
            )
        )

    def add_error(
        self,
        code: str,
        title: str,
        message: str,
        square: str | None = None,
        suggestion: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        self.add(code, "error", title, message, square, suggestion, details)

    def add_warning(
        self,
        code: str,
        title: str,
        message: str,
        square: str | None = None,
        suggestion: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        self.add(code, "warning", title, message, square, suggestion, details)

    def add_info(
        self,
        code: str,
        title: str,
        message: str,
        square: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        self.add(code, "info", title, message, square, None, details)

    @property
    def errors(self) -> list[DiagnosticItem]:
        return [i for i in self.items if i.severity == "error"]

    @property
    def warnings(self) -> list[DiagnosticItem]:
        return [i for i in self.items if i.severity == "warning"]

    @property
    def has_errors(self) -> bool:
        return len(self.errors) > 0

    @property
    def has_warnings(self) -> bool:
        return len(self.warnings) > 0

    def to_dict(self) -> dict[str, Any]:
        errors = [i.to_dict() for i in self.items if i.severity == "error"]
        warnings = [i.to_dict() for i in self.items if i.severity == "warning"]
        infos = [i.to_dict() for i in self.items if i.severity == "info"]
        return {
            "timestamp": self.timestamp,
            "summary": {
                "error_count": len(errors),
                "warning_count": len(warnings),
                "info_count": len(infos),
                "status": "error" if errors else ("warning" if warnings else "ok"),
            },
            "errors": errors,
            "warnings": warnings,
            "infos": infos,
            "all_items": [i.to_dict() for i in self.items],
        }
