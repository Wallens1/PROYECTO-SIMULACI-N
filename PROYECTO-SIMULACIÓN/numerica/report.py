from dataclasses import dataclass, field
from typing import List

@dataclass
class StepReport:
    title: str = "Reporte de solución"
    sections: List[str] = field(default_factory=list)

    def add_title(self, t: str):
        self.title = t

    def add(self, text: str):
        self.sections.append(text)

    def add_hr(self):
        self.sections.append("-" * 70)

    def render_text(self) -> str:
        out = []
        out.append(f"\n{'='*70}\n{self.title}\n{'='*70}")
        out.extend(self.sections)
        out.append(f"{'='*70}\n")
        return "\n".join(out)
