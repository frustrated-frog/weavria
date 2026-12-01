"""Host projection port; Runtime does not interpret Harness task schemas."""

from typing import Literal, Protocol, runtime_checkable

from weavria.core import SemanticSnapshot, TaskInput, TaskModelView, ToolRecord


class TaskModelProjector(Protocol):
    """Keep definition, Work identity and capacity stable within one task revision.

    Progress, accepted-source versions and phase may change. A view is a model input,
    never an authority to execute tools or accept completion.

    投影器可通过稳定字符串 resume_version 把影响决策的配置绑定到会话续跑。
    缺省或 None 沿用已有的恢复配置表示。
    """

    @property
    def version(self) -> str: ...

    def project(
        self,
        task: TaskInput,
        snapshot: SemanticSnapshot,
        *,
        phase: Literal["decision", "synthesis"],
        max_instruction_bytes: int,
    ) -> TaskModelView: ...


@runtime_checkable
class SettledReadProjector(Protocol):
    """可选的决策视图扩展。在一个已结算的单读之后、仅余一次工具额度时调用。"""

    def after_settled_read(
        self,
        view: TaskModelView,
        task: TaskInput,
        snapshot: SemanticSnapshot,
        record: ToolRecord,
    ) -> TaskModelView: ...
