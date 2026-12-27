#!/usr/bin/env python3
"""Build MkDocs pages from the canonical manuscripts.

The manuscripts in ../书稿 are the only editable source. This script splits
multi-chapter Markdown files at level-one headings and writes generated pages
to ./docs in a stable reading order.
"""

from pathlib import Path
from typing import List, Optional
import posixpath
import re
import shutil


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "书稿"
DOCS = HERE / "docs"


BOOKS = [
    {
        "directory": "01-perception",
        "title": "第一册 · 现代视觉算法",
        "description": "卷积，检测分割与视觉骨干。",
        "source": "第一册 现代视觉算法",
        "files": [
            "00 目录总览.md",
            "第一部分 表征/第1章 卷积.md",
            "第一部分 表征/第2章 深入理解图像分类.md",
            "第一部分 表征/第3章 深度残差网络.md",
            "第一部分 表征/第4章 高效卷积.md",
            "第一部分 表征/第5章 多尺度.md",
            "第二部分 密集预测/第6章 目标检测.md",
            "第二部分 密集预测/第7章 其他下游任务设计.md",
            "第三部分 视觉 Transformer/第8章 ViT.md",
            "第三部分 视觉 Transformer/第9章 transformer的现在完成时.md",
        ],
    },
    {
        "directory": "02-vlm",
        "title": "第二册 · 视觉语言建模",
        "description": "CLIP，连接器与视觉语言模型。",
        "source": "第二册 视觉语言建模",
        "files": [
            "00 目录总览.md",
            "第一部分 图文任务/导读.md",
            "第一部分 图文任务/第1章 基础任务.md",
            "第一部分 图文任务/第2章 进阶任务.md",
            "第一部分 图文任务/第3章 图文条件文本生成.md",
            "第二部分 VLM核心架构/第4章 建模.md",
            "第二部分 VLM核心架构/第5章 视觉编码器.md",
            "第二部分 VLM核心架构/第6章 跨模态.md",
            "第二部分 VLM核心架构/第7章 高分辨率与视频.md",
            "第三部分 训练与推理/导读.md",
            "第三部分 训练与推理/第8章 数据与训练.md",
            "第三部分 训练与推理/第9章 VLM推理优化.md",
            "第三部分 训练与推理/第10章 多模态评测.md",
            "第四部分 适配/导读.md",
            "第四部分 适配/第11章 下游任务微调.md",
            "第四部分 适配/第12章 轻量化.md",
            "附录/幻觉.md",
            "附录/统一多模态模型.md",
            "附录/现代VLM.md",
        ],
    },
    {
        "directory": "03-generation",
        "title": "第三册 · 视觉生成",
        "description": "生成基础，图像与视频生成，世界模型，训练与加速。",
        "source": "第三册 视觉生成",
        "files": [
            "00 目录总览.md",
            "第一部分 生成基础/导读.md",
            "第一部分 生成基础/第1章 基础数学.md",
            "第一部分 生成基础/第2章 GAN.md",
            "第一部分 生成基础/第3章 Latent.md",
            "第二部分 图像生成系统/导读.md",
            "第二部分 图像生成系统/第4章 Diffusion.md",
            "第二部分 图像生成系统/第5章 LDM.md",
            "第二部分 图像生成系统/第6章 生成网络.md",
            "第二部分 图像生成系统/第7章 Pipeline.md",
            "第二部分 图像生成系统/第8章 连续生成.md",
            "第二部分 图像生成系统/第9章 Flow Matching.md",
            "第三部分 可控图像生成/导读.md",
            "第三部分 可控图像生成/第10章 图像控制.md",
            "第三部分 可控图像生成/第11章 图像编辑.md",
            "第三部分 可控图像生成/第12章 主体保护与图像合成.md",
            "第三部分 可控图像生成/第13章 一致性与个性化.md",
            "第三部分 可控图像生成/第14章 人像生成与编辑.md",
            "第三部分 可控图像生成/第15章 虚拟试穿.md",
            "第三部分 可控图像生成/第16章 图像恢复与增强.md",
            "第三部分 可控图像生成/第17章 商品与视觉设计.md",
            "第三部分 可控图像生成/第18章 风格与场景生成.md",
            "第三部分 可控图像生成/第19章 图像训练数据.md",
            "第三部分 可控图像生成/第20章 现代图像生成模型.md",
            "第三部分 可控图像生成/专题一 图像生成模型架构解析.md",
            "第三部分 可控图像生成/第21章 图像生成系统实战.md",
            "第四部分 自回归与并行生成/导读.md",
            "第四部分 自回归与并行生成/第22章 图像自回归.md",
            "第四部分 自回归与并行生成/第23章 并行生成.md",
            "第四部分 自回归与并行生成/第24章 统一模型.md",
            "第五部分 视频生成/导读.md",
            "第五部分 视频生成/第25章 视频表示.md",
            "第五部分 视频生成/第26章 视频模型.md",
            "第五部分 视频生成/第27章 运动控制.md",
            "第五部分 视频生成/第28章 长视频.md",
            "第五部分 视频生成/第29章 多镜头设计.md",
            "第五部分 视频生成/第30章 音视频.md",
            "第五部分 视频生成/第31章 视频编辑.md",
            "第五部分 视频生成/第32章 视频数据.md",
            "第五部分 视频生成/第33章 现代视频生成模型.md",
            "第五部分 视频生成/专题二 视频生成模型架构解析.md",
            "第六部分 世界模型/导读.md",
            "第六部分 世界模型/第34章 交互式生成.md",
            "第六部分 世界模型/第35章 JEPA 与动作规划.md",
            "第七部分 训练与加速/导读.md",
            "第七部分 训练与加速/第36章 训练方法.md",
            "第七部分 训练与加速/第37章 少步生成.md",
            "第七部分 训练与加速/第38章 一致性模型.md",
            "第七部分 训练与加速/第39章 分布蒸馏.md",
            "第七部分 训练与加速/第40章 生成评测.md",
            "第七部分 训练与加速/第41章 推理优化.md",
            "附录/生成技术与业务覆盖.md",
        ],
    },
]


# 三册全文同步
ACTIVE_BOOK_DIRS = {"01-perception", "02-vlm", "03-generation"}
COMING_SOON_DIRS = ()
HOME = """\
---
hide:
  - navigation
  - toc
---

# 现代视觉模型

<div class="book-list">
  <a href="01-perception/">第一册 · 现代视觉算法</a>
  <a href="02-vlm/">第二册 · 视觉语言建模</a>
  <a href="03-generation/">第三册 · 视觉生成</a>
</div>
"""

COMING_SOON = """\
---
hide:
  - navigation
  - toc
---

<div class="coming-soon-page" markdown="0">
  <p class="coming-soon-label">尚在编纂</p>
</div>
"""


def split_h1(markdown):
    """Split Markdown into complete sections starting with a level-one heading.

    Headings inside fenced code blocks (``` ... ```) are ignored, so Python
    comments like ``# continue training`` do not become separate pages.
    """
    matches = []
    in_fence = False
    for match in re.finditer(r"(?m)^(```.*|# (?!#)(.+?))\s*$", markdown):
        line = match.group(0)
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        title = match.group(2)
        if title is None:
            continue
        matches.append((match.start(), title.strip()))
    if not matches:
        return []
    sections = []
    for index, (start, title) in enumerate(matches):
        end = matches[index + 1][0] if index + 1 < len(matches) else len(markdown)
        sections.append((title, markdown[start:end].strip() + "\n"))
    return sections


def front_matter(title, nav_group: Optional[str] = None):
    safe = title.replace('"', '\\"')
    lines = ["---", f'title: "{safe}"']
    if nav_group:
        lines.append(f'nav_group: "{nav_group}"')
    lines.append("---\n\n")
    return "\n".join(lines)


def write_text(path, text, written, changed):
    """Update a generated page only when content changes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    written.add(path.resolve())
    if path.exists() and path.read_text(encoding="utf-8") == text:
        return
    path.write_text(text, encoding="utf-8")
    changed.add(path)


def copy_asset(src, dst, written, changed):
    dst.parent.mkdir(parents=True, exist_ok=True)
    written.add(dst.resolve())
    if dst.exists() and dst.read_bytes() == src.read_bytes():
        return
    shutil.copy2(src, dst)
    changed.add(dst)


def _manuscript_stem_key(filename: str) -> Optional[str]:
    """Stable id for a chapter file when only the title after the stem changes.

    ``序章 一个行程助手在算什么.md`` and ``序章 案例：行程助手.md`` share key
    ``序章``; ``第6章 rope.md`` / ``第6章 位置表示.md`` share ``第6章``.
    """
    if filename.startswith("序章"):
        return "序章"
    if filename.startswith("尾声") or filename.startswith("结语"):
        return "尾声"
    if filename == "导读.md" or filename.startswith("导读"):
        return "导读"
    m = re.match(r"(附录[A-Za-z])", filename)
    if m:
        return m.group(1)
    m = re.match(r"(第\d+章)", filename)
    if m:
        return m.group(1)
    if "目录总览" in filename:
        return "目录总览"
    return None


def resolve_manuscript(source_dir: Path, relative_path: str) -> Path:
    """Resolve a listed manuscript path; tolerate folder and title renames.

    Order: exact path → same filename under 第N部分* → same stem key
    (序章 / 第N章 / 附录X / 导读 / 尾声) in the listed directory, then anywhere
    under the book root.
    """
    direct = source_dir / relative_path
    if direct.is_file():
        return direct

    rel = Path(relative_path)
    name = rel.name
    part_key = None
    if rel.parts:
        m = re.match(r"(第.+?部分)", rel.parts[0])
        if m:
            part_key = m.group(1)
        elif rel.parts[0].startswith("附录"):
            part_key = "附录"

    def _prefer_part(paths: List[Path]) -> List[Path]:
        if not part_key or not paths:
            return paths
        prefer = [
            p
            for p in paths
            if any(
                part.startswith(part_key)
                for part in p.relative_to(source_dir).parts
            )
        ]
        # 有部分前缀时绝不回落到其他部分的同名导读，避免静默串稿
        return prefer

    def _finish(candidates: List[Path]) -> Optional[Path]:
        candidates = _prefer_part(candidates)
        if len(candidates) == 1:
            found = candidates[0].relative_to(source_dir).as_posix()
            print(f"[sync] path moved: {relative_path} -> {found}")
            return candidates[0]
        if len(candidates) > 1:
            opts = ", ".join(
                p.relative_to(source_dir).as_posix() for p in candidates
            )
            raise FileNotFoundError(
                f"Ambiguous manuscript for {relative_path!r}; candidates: {opts}"
            )
        return None

    by_name = [p for p in source_dir.rglob(name) if p.is_file()]
    hit = _finish(by_name)
    if hit is not None:
        return hit

    stem_key = _manuscript_stem_key(name)
    if stem_key:
        parent_listed = (source_dir / rel).parent
        same_dir = []
        if parent_listed.is_dir():
            same_dir = [
                p
                for p in parent_listed.iterdir()
                if p.is_file()
                and p.suffix == ".md"
                and _manuscript_stem_key(p.name) == stem_key
            ]
        hit = _finish(same_dir)
        if hit is not None:
            return hit

        by_stem = [
            p
            for p in source_dir.rglob("*.md")
            if p.is_file() and _manuscript_stem_key(p.name) == stem_key
        ]
        # 导读/尾声在多个部分下会撞名：已用 part_key 收窄
        hit = _finish(by_stem)
        if hit is not None:
            return hit

    raise FileNotFoundError(f"Missing manuscript: {direct}")


def materialize_local_images(text, source_path, output_dir, written, changed):
    """Copy relative figure files next to the chapter into docs/<book>/figures/.

    Manuscript may use ``figures/foo.jpg`` (relative to the .md file). Generated
    pages live flat under the book docs dir, so links are rewritten to
    ``figures/<basename>``. Alt text may contain ``]`` (e.g. ``[]``), so parse
    with ``![`` … ``](`` … ``)`` rather than a naive character class.
    """
    parts = []
    i = 0
    while True:
        start = text.find("![", i)
        if start < 0:
            parts.append(text[i:])
            break
        mid = text.find("](", start + 2)
        if mid < 0:
            parts.append(text[i:])
            break
        end = text.find(")", mid + 2)
        if end < 0:
            parts.append(text[i:])
            break
        parts.append(text[i:start])
        alt = text[start + 2 : mid]
        raw = text[mid + 2 : end].strip()
        if raw.startswith("<") and ">" in raw:
            path_part = raw[1 : raw.index(">")].strip()
        else:
            path_part = raw.split()[0].strip("\"'")
        if path_part.startswith(("http://", "https://", "/", "data:")):
            parts.append(text[start : end + 1])
        else:
            src = (source_path.parent / path_part).resolve()
            if not src.is_file():
                # 缺图不阻断整站同步；站点先上线正文，图后补
                print(
                    f"[sync] missing figure (skipped): {source_path.name}: {path_part}",
                    flush=True,
                )
                i = end + 1
                continue
            dst = output_dir / "figures" / src.name
            copy_asset(src, dst, written, changed)
            parts.append(f"![{alt}](figures/{src.name})")
        i = end + 1
    return "".join(parts)


def _part_dir_name(relative_path: str) -> Optional[str]:
    """「第二部分 VLM核心架构/第4章 …」→「第二部分 VLM核心架构」。"""
    top = Path(relative_path).parts[0] if Path(relative_path).parts else ""
    if re.match(r"第.+部分", top):
        return top
    return None


def _is_part_intro(relative_path: str) -> bool:
    name = Path(relative_path).name
    return name == "导读.md" or name.startswith("导读")


def write_book(book, written, changed):
    source_dir = SOURCE / book["source"]
    output_dir = DOCS / book["directory"]
    page_number = 0
    kept_names = {"index.md"}
    index_text = ""
    first_pages = {}
    chapter_links = {}
    # 每个「第N部分 …」在侧栏都要有入口页：有导读用导读，没有则写空标题页
    emitted_parts: set = set()

    def emit_page(title: str, body: str, nav_group: Optional[str] = None, *, source=None):
        nonlocal page_number
        page_number += 1
        filename = f"{page_number:02d}.md"
        kept_names.add(filename)
        text = front_matter(title, nav_group=nav_group) + body
        if source and ".md>)" in text:
            # 正文可能引用后面尚未编号的章节，等全册分页后再写入。
            chapter_links[filename] = (source.parent.as_posix(), text)
        else:
            write_text(output_dir / filename, text, written, changed)

    for file_index, relative_path in enumerate(book["files"]):
        part = _part_dir_name(relative_path)
        is_intro = _is_part_intro(relative_path)

        # 部分下第一篇不是导读时，先插一张只有部分名的空页，避免侧栏并进上一部分
        if part and part not in emitted_parts and not is_intro:
            emitted_parts.add(part)
            emit_page(part, f"# {part}\n")

        source_path = resolve_manuscript(source_dir, relative_path)
        text = materialize_local_images(
            source_path.read_text(encoding="utf-8"),
            source_path,
            output_dir,
            written,
            changed,
        )

        if file_index == 0:
            title = split_h1(text)[0][0]
            # 目录总览：隐藏右侧页内 TOC，避免整册大纲全展开
            index_fm = (
                "---\n"
                f'title: "{title}"\n'
                "hide:\n"
                "  - toc\n"
                "---\n\n"
            )
            index_text = index_fm + text
            continue

        # 源路径在「附录/」下时，侧栏必须挂到「附录」分组；
        # 标题不一定带「附录」前缀（第二册幻觉/现代VLM 等）。
        nav_group = None
        if Path(relative_path).parts and Path(relative_path).parts[0].startswith(
            "附录"
        ):
            nav_group = "附录"

        if part and is_intro:
            emitted_parts.add(part)

        source = source_path.relative_to(source_dir)
        for title, section in split_h1(text):
            emit_page(title, section, nav_group=nav_group, source=source)
            page = f"{page_number:02d}.md"
            first_pages.setdefault(relative_path, page)
            first_pages.setdefault(source.as_posix(), page)

    # 书稿目录使用原文件名，网站按实际分页后的编号链接到各章首页。
    for source, page in first_pages.items():
        index_text = index_text.replace(f"](<{source}>)", f"]({page})")
    write_text(output_dir / "index.md", index_text, written, changed)

    # 正文的相对链接从原稿所在的目录算起，生成的页面则在同一目录。
    for filename, (parent, text) in chapter_links.items():
        for source, page in first_pages.items():
            target = posixpath.relpath(source, parent)
            text = text.replace(f"](<{target}>)", f"]({page})")
        write_text(output_dir / filename, text, written, changed)

    if output_dir.exists():
        for path in output_dir.glob("*.md"):
            if path.name not in kept_names:
                path.unlink()
                changed.add(path)


def prune_orphans(written, changed):
    if not DOCS.exists():
        return
    for path in DOCS.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix == ".tmp" or path.name.endswith(".tmp"):
            path.unlink()
            changed.add(path)
            continue
        if path.resolve() not in written:
            path.unlink()
            changed.add(path)
    for path in sorted(DOCS.rglob("*"), reverse=True):
        if path.is_dir() and not any(path.iterdir()):
            path.rmdir()


def _page_front_matter(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    meta: dict = {}
    m = re.search(r"(?s)^---\n(.*?)\n---\n", text)
    if m:
        for line in m.group(1).splitlines():
            kv = re.match(r'^([A-Za-z_]+):\s*"(.*)"\s*$', line.strip())
            if kv:
                meta[kv.group(1)] = kv.group(2).strip()
    if "title" not in meta:
        hm = re.search(r"(?m)^#\s+(.+?)\s*$", text)
        meta["title"] = hm.group(1).strip() if hm else path.stem
    return meta


def _page_nav_title(path: Path) -> str:
    return _page_front_matter(path).get("title") or path.stem


def _page_is_appendix(path: Path) -> bool:
    meta = _page_front_matter(path)
    if meta.get("nav_group") == "附录":
        return True
    title = meta.get("title") or ""
    return title.startswith("附录")


def build_nav_yaml() -> str:
    """显式 nav：中文册名，避免侧栏出现 01 architecture。"""
    lines = ["nav:", '  - "现代视觉模型": index.md']
    for book in BOOKS:
        directory = book["directory"]
        title = book["title"].replace('"', '\\"')
        if directory in COMING_SOON_DIRS:
            # 解禁进侧栏，但仍只挂尚在编纂占位页
            lines.append(f'  - "{title}": {directory}/index.md')
            continue
        if directory not in ACTIVE_BOOK_DIRS:
            continue
        lines.append(f'  - "{title}":')
        lines.append(f"    - {directory}/index.md")
        pages = sorted((DOCS / directory).glob("[0-9][0-9].md"))
        appendix_open = False
        for page in pages:
            page_title = _page_nav_title(page).replace('"', '\\"')
            is_appendix = _page_is_appendix(page)
            if is_appendix and not appendix_open:
                lines.append('    - "附录":')
                appendix_open = True
            if appendix_open:
                # 一旦进入附录分组，后续页都挂在下面（册末附录块）
                nav_label = "导读" if page_title == "附录" else page_title
                lines.append(
                    f'      - "{nav_label}": {directory}/{page.name}'
                )
            else:
                lines.append(f'    - "{page_title}": {directory}/{page.name}')
    return "\n".join(lines) + "\n"


def write_mkdocs_nav() -> None:
    mkdocs = HERE / "mkdocs.yml"
    text = mkdocs.read_text(encoding="utf-8")
    begin, end = "# BEGIN_NAV", "# END_NAV"
    block = f"{begin}\n{build_nav_yaml()}{end}"
    if begin in text and end in text:
        text = re.sub(
            re.escape(begin) + r".*?" + re.escape(end),
            block,
            text,
            count=1,
            flags=re.S,
        )
    else:
        text = text.rstrip() + "\n\n" + block + "\n"
    mkdocs.write_text(text, encoding="utf-8")


def main():
    written = set()
    changed = set()
    (DOCS / "stylesheets").mkdir(parents=True, exist_ok=True)
    (DOCS / "javascripts").mkdir(parents=True, exist_ok=True)
    (DOCS / "assets").mkdir(parents=True, exist_ok=True)

    write_text(DOCS / "index.md", HOME, written, changed)
    copy_asset(
        HERE / "assets" / "favicon.png",
        DOCS / "assets" / "favicon.png",
        written,
        changed,
    )
    copy_asset(
        HERE / "stylesheets" / "extra.css",
        DOCS / "stylesheets" / "extra.css",
        written,
        changed,
    )
    copy_asset(
        HERE / "javascripts" / "mathjax-config.js",
        DOCS / "javascripts" / "mathjax-config.js",
        written,
        changed,
    )
    copy_asset(
        HERE / "javascripts" / "formula-flow.js",
        DOCS / "javascripts" / "formula-flow.js",
        written,
        changed,
    )
    copy_asset(
        HERE / "javascripts" / "vendor" / "tex-mml-chtml.js",
        DOCS / "javascripts" / "vendor" / "tex-mml-chtml.js",
        written,
        changed,
    )

    for book in BOOKS:
        if book["directory"] not in ACTIVE_BOOK_DIRS:
            continue
        write_book(book, written, changed)

    for directory in COMING_SOON_DIRS:
        out = DOCS / directory
        out.mkdir(parents=True, exist_ok=True)
        write_text(out / "index.md", COMING_SOON, written, changed)

    prune_orphans(written, changed)
    write_mkdocs_nav()
    page_count = len(list(DOCS.rglob("*.md")))
    print(
        f"Generated {page_count} Markdown pages in {DOCS}"
        + (f" ({len(changed)} changed)" if changed else " (unchanged)")
    )
    return bool(changed)


if __name__ == "__main__":
    main()
