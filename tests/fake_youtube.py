"""An in-memory fake of the YouTube Data API endpoints we use, served via httpx.MockTransport."""

import httpx

CHANNELS = {
    f"UC{'a' * 21}{i}": {
        "title": f"Creator {i}",
        "handle": f"creator{i}",
        "videos": [f"vid{i}_{j}" for j in range(5)],
    }
    for i in range(3)
}


def handler(request: httpx.Request, calls: list | None = None) -> httpx.Response:
    if calls is not None:
        calls.append(request.url.path)
    q = request.url.params
    path = request.url.path.rsplit("/", 1)[-1]
    if path == "channels":
        if "forHandle" in q:
            ids = [c for c, d in CHANNELS.items() if d["handle"] == q["forHandle"]]
            return httpx.Response(200, json={"items": [{"id": i} for i in ids]})
        items = [
            {
                "id": cid,
                "snippet": {"title": CHANNELS[cid]["title"], "description": "modest fashion"},
                "statistics": {"subscriberCount": "1000", "videoCount": "5"},
                "contentDetails": {"relatedPlaylists": {"uploads": "UU" + cid[2:]}},
            }
            for cid in q["id"].split(",")
            if cid in CHANNELS
        ]
        return httpx.Response(200, json={"items": items})
    if path == "playlistItems":
        cid = "UC" + q["playlistId"][2:]
        if not CHANNELS[cid]["videos"]:
            return httpx.Response(404)
        vids = CHANNELS[cid]["videos"]
        start = int(q.get("pageToken", 0))
        n = int(q["maxResults"])
        page = vids[start : start + n]
        body = {"items": [{"contentDetails": {"videoId": v}} for v in page]}
        if start + n < len(vids):
            body["nextPageToken"] = str(start + n)
        return httpx.Response(200, json=body)
    if path == "videos":
        items = []
        for v in q["id"].split(","):
            i = v[3:].split("_")[0]
            cid = list(CHANNELS)[int(i)]
            items.append({
                "id": v,
                "snippet": {"channelId": cid, "title": f"Video {v}", "publishedAt":
                            "2026-11-01T12:00:00Z", "thumbnails": {"high": {"url": "http://t"}}},
                "statistics": {"viewCount": "100", "likeCount": "10"},
            })
        return httpx.Response(200, json={"items": items})
    if path == "search":
        return httpx.Response(200, json={"items": [{"snippet": {"channelId": list(CHANNELS)[2]}}]})
    return httpx.Response(404)
