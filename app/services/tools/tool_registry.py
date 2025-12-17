TOOLS = [
    {
        "name": "web_search",
        "scope": "server",
        "description": "Search the web for up-to-date info.",
        "schema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
    },
    {
        "name": "camera.get_cameras",
        "scope": "client",
        "description": "List front/back cameras available on device.",
        "schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "camera.use",
        "scope": "client",
        "description": "Switch active camera to front/back.",
        "schema": {
            "type": "object",
            "properties": {"camera": {"type": "string", "enum": ["front", "back"]}},
            "required": ["camera"],
        },
    },
]
