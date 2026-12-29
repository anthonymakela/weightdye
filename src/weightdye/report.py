"""Results of the checks."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Failure:
    """A failed check for one tensor."""

    check: str
    name: str
    count: int
    aliases: tuple[str, ...] = ()

    def __str__(self) -> str:
        text = f"{self.check}: {self.name} ({self.count} elements)"
        return f"{text}, identical to {', '.join(self.aliases)}" if self.aliases else text


@dataclass(frozen=True)
class Report:
    """The outcome of all checks."""

    failures: tuple[Failure, ...]
    exemptions: dict[str, str]
    unused_exemptions: dict[str, str]
    conserved_exemptions: dict[str, str]
    unused_conserved_exemptions: dict[str, str]
    uncovered_buffers: dict[str, int]

    def raise_if_failed(self) -> None:
        if self.failures:
            raise AssertionError(str(self))

    def __str__(self) -> str:
        n = len(self.failures)
        lines = [f"{n} flag{'s' if n > 1 else ''}" if n else "clean"]
        lines += [f"  {f}" for f in self.failures]
        lines += [f"  exempt from covered: {glob} ({reason})" for glob, reason in self.exemptions.items()]
        lines += [f"  exempt from conserved: {glob} ({reason})" for glob, reason in self.conserved_exemptions.items()]
        unused = [*self.unused_exemptions.items(), *self.unused_conserved_exemptions.items()]
        lines += [f"  unused exemption: {glob} ({reason})" for glob, reason in unused]
        lines += [f"  buffer without a source: {name} ({n} elements)" for name, n in self.uncovered_buffers.items()]
        return "\n".join(lines)
