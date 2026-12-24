"""Small HTTP client for the FastAPI service. The Streamlit pages only talk to the API,
so the UI has no database access and no way around the API's checks."""

import httpx


class ApiError(Exception):
    def __init__(self, status: int | None, detail: str):
        super().__init__(f"{status}: {detail}" if status else detail)
        self.status = status
        self.detail = detail


class ApiClient:
    def __init__(self, base_url: str, admin_token: str | None = None, http: httpx.Client | None = None):
        # Local models on a CPU can take minutes for one agent turn.
        self.http = http or httpx.Client(base_url=base_url, timeout=600)
        self.admin_headers = {"X-Admin-Token": admin_token or ""}

    def _request(self, method: str, path: str, **kwargs) -> dict | list:
        try:
            response = self.http.request(method, path, **kwargs)
        except httpx.TransportError as e:
            raise ApiError(None, f"Can't reach the API at {self.http.base_url} ({type(e).__name__}).") from None
        if response.is_error:
            try:
                detail = response.json().get("detail", response.text)
            except ValueError:
                detail = response.text
            raise ApiError(response.status_code, str(detail))
        return response.json()

    def chat(self, customer_id: str, message: str, conversation_id: str | None = None) -> dict:
        return self._request("POST", "/chat", headers={"X-Customer-Id": customer_id},
                             json={"message": message, "conversation_id": conversation_id})

    def refunds(self, status: str = "pending_approval") -> list[dict]:
        return self._request("GET", "/admin/refunds", params={"status": status}, headers=self.admin_headers)

    def decide(self, refund_id: int, approve: bool, reviewer: str) -> dict:
        return self._request("POST", f"/admin/refunds/{refund_id}/decision", headers=self.admin_headers,
                             json={"approve": approve, "reviewer": reviewer})

    def metrics(self, hours: int = 24) -> dict:
        return self._request("GET", "/admin/metrics", params={"hours": hours}, headers=self.admin_headers)
