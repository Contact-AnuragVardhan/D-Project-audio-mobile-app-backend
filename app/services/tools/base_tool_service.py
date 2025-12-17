#app/services/tools/base_tool_service.py
from abc import ABC, abstractmethod

class BaseToolService(ABC):

    @abstractmethod
    async def cleanup(self) -> None:
        pass
