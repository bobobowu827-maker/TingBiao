"""Read the visible text of a locally captured Feishu test payload."""


def visible_text(payload: dict) -> str:
    content = payload.get("content") or {}
    if payload.get("msg_type") != "post":
        return str(content.get("text") or "")
    post = content["post"]["zh_cn"]
    return "\n".join([
        post.get("title", ""),
        *("".join(node.get("text", "") for node in row) for row in post["content"]),
    ])
