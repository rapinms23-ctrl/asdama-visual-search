from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from .config import load_config
from .search import STATUS_AMBIGUOUS, STATUS_FOUND, VisualSearchEngine

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def print_result(console: Console, query_path: Path, res_dict: dict) -> None:
    status = res_dict["status"]
    if status == STATUS_FOUND:
        style = "bold green"
        label = "НАЙДЕН"
    elif status == STATUS_AMBIGUOUS:
        style = "bold yellow"
        label = "НЕ ОПРЕДЕЛЁН ТОЧНО (ДО 3 ВАРИАНТОВ)"
    else:
        style = "bold red"
        label = "НЕ НАЙДЕН В БАЗЕ"

    header = (
        f"[{style}]{label}[/{style}]\n"
        f"Запрос: [bold]{query_path}[/bold]\n"
        f"Сообщение: {res_dict['message']}\n"
        f"Причина: [dim]{res_dict.get('reason', '')}[/dim]\n"
        f"Top-1 score: [cyan]{res_dict['top_score']:.4f}[/cyan] | "
        f"Margin (top1-top2): [cyan]{res_dict['margin']:.4f}[/cyan] | "
        f"Время: {res_dict['elapsed_ms']:.1f} мс"
    )
    console.print(Panel(header, title="Результат поиска ASDAMA", border_style=style))

    candidates = res_dict.get("candidates", [])
    if status == STATUS_FOUND and candidates:
        c = candidates[0]
        table = Table(show_header=False, box=None, padding=(0, 2))
        table.add_row("[bold]Название:[/bold]", c["title"])
        table.add_row("[bold]Артикул:[/bold]", str(c["nm_id"]))
        table.add_row("[bold]Ссылка:[/bold]", c["url"])
        table.add_row("[bold]Фото в базе:[/bold]", c["best_image"])
        table.add_row("[bold]Сходство:[/bold]", f"{c['score']:.4f}  ({c['encoder_scores']})")
        console.print(table)
    elif status == STATUS_AMBIGUOUS and candidates:
        console.print("[bold yellow]Похожие варианты (до 3):[/bold yellow]")
        for idx, c in enumerate(candidates, start=1):
            table = Table(show_header=False, box=None, padding=(0, 2))
            table.add_row(f"[bold]#{idx}[/bold]", f"[bold]{c['title']}[/bold]")
            table.add_row("", f"Артикул: [bold]{c['nm_id']}[/bold] | Score: [cyan]{c['score']:.4f}[/cyan] ({c['encoder_scores']})")
            table.add_row("", f"Ссылка: {c['url']}")
            table.add_row("", f"Фото в базе: {c['best_image']}")
            console.print(table)
    elif candidates:
        c = candidates[0]
        console.print(
            f"[dim]Ближайший кандидат в базе (ниже порога {res_dict['thresholds_used']['t_low']:.3f}): "
            f"{c['title']} (арт. {c['nm_id']}, score={c['score']:.4f})[/dim]"
        )
    console.print()


def main() -> int:
    parser = argparse.ArgumentParser(description="Поиск игрушки ASDAMA по фото в локальной базе Wildberries")
    parser.add_argument("target", help="Путь к фотографии или папке с фотографиями")
    parser.add_argument("--config", default=None, help="Путь к config.yaml")
    parser.add_argument("--json", action="store_true", help="Вывести результат в JSON")
    args = parser.parse_args()

    target = Path(args.target)
    if not target.exists():
        print(f"Ошибка: путь не найден: {target}", file=sys.stderr)
        return 1

    if target.is_dir():
        query_files = sorted(p for p in target.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    else:
        query_files = [target]

    if not query_files:
        print(f"Ошибка: не найдено изображений по пути: {target}", file=sys.stderr)
        return 1

    cfg = load_config(args.config)
    engine = VisualSearchEngine(cfg, load_models=True)
    console = Console()

    outputs = []
    for qp in query_files:
        res = engine.search(qp).to_dict()
        res["query_file"] = str(qp)
        outputs.append(res)
        if not args.json:
            print_result(console, qp, res)

    if args.json:
        print(json.dumps(outputs if len(outputs) > 1 else outputs[0], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
