"""Small IDML files built in code for the tests (no customer files in the repo)."""

from __future__ import annotations

import io
import pathlib
import zipfile
from xml.sax.saxutils import quoteattr

import reportlab

FONT_DIR = pathlib.Path(reportlab.__file__).parent / "fonts"
PS = "BitstreamVeraSans-Roman"


def vera(postscript_name: str, _family: str = "", _style: str = "") -> bytes | None:
    return (FONT_DIR / "Vera.ttf").read_bytes() if postscript_name == PS else None


def attrs(**kw) -> str:
    return "".join(f" {k}={quoteattr(str(v))}" for k, v in kw.items())


def path(x0, y0, x1, y1) -> str:
    pts = "".join(f'<PathPointType Anchor="{x} {y}" LeftDirection="{x} {y}" RightDirection="{x} {y}"/>'
                  for x, y in ((x0, y0), (x0, y1), (x1, y1), (x1, y0)))
    return (f'<PathGeometry><GeometryPathType PathOpen="false"><PathPointArray>{pts}</PathPointArray>'
            f'</GeometryPathType></PathGeometry>')


def shape(ident, box, kind="Rectangle", inner="", fill="Color/Red", move=(0, 0), **kw) -> str:
    return (f'<{kind} Self="{ident}" ItemTransform="1 0 0 1 {move[0]} {move[1]}"'
            f'{attrs(**({"FillColor": fill, "StrokeWeight": 0} | kw))}><Properties>{path(*box)}</Properties>'
            f'{inner}</{kind}>')


def frame(ident, story, box, **kw) -> str:
    return shape(ident, box, "TextFrame", fill="Swatch/None", ParentStory=story, **kw)


def run(text, **kw) -> str:
    """One styled run; ``text`` may hold <Br/> or processing instructions."""
    return f"<CharacterStyleRange{attrs(**kw)}>{text}</CharacterStyleRange>"


def para(*runs, **kw) -> str:
    return f"<ParagraphStyleRange{attrs(**kw)}>{''.join(runs)}</ParagraphStyleRange>"


def content(text) -> str:
    return f"<Content>{text}</Content>"


def page(ident="p1", x=0, y=-50, master="n", **kw) -> str:
    """A 200 x 100 pt page whose corner is at (x, y) on the spread."""
    return (f'<Page Self="{ident}" Name="{ident}" GeometricBounds="0 0 100 200" AppliedMaster="{master}"'
            f' ItemTransform="1 0 0 1 {x} {y}"{attrs(**kw)}/>')


STYLES = """<Styles><RootCharacterStyleGroup>
<CharacterStyle Self="CharacterStyle/$ID/[No character style]"/>
<CharacterStyle Self="CharacterStyle/Red" FillColor="Color/Red"/>
</RootCharacterStyleGroup><RootParagraphStyleGroup>
<ParagraphStyle Self="ParagraphStyle/Base" PointSize="10" FillColor="Color/Black" FontStyle="Roman">
 <Properties><AppliedFont>Vera Sans</AppliedFont><Leading type="unit">12</Leading></Properties></ParagraphStyle>
<ParagraphStyle Self="ParagraphStyle/Caps" Capitalization="AllCaps" Justification="CenterAlign">
 <Properties><BasedOn type="object">ParagraphStyle/Base</BasedOn></Properties></ParagraphStyle>
</RootParagraphStyleGroup></Styles>"""

GRAPHIC = """<Graphic><Color Self="Color/Red" Model="Process" Space="CMYK" ColorValue="0 100 100 0" Name="Red"/>
<Color Self="Color/Black" Model="Process" Space="CMYK" ColorValue="0 0 0 100" Name="Black"/>
<Color Self="Color/Brand" Model="Spot" Space="CMYK" ColorValue="100 0 0 0" Name="PANTONE 321 C"/>
<Swatch Self="Swatch/None" Name="None"/></Graphic>"""

FONTS = f"""<Fonts><FontFamily Self="f" Name="Vera Sans">
<Font Self="f1" FontFamily="Vera Sans" FontStyleName="Roman" PostScriptName="{PS}"/></FontFamily></Fonts>"""


def build(spreads, stories=None, masters=(), layers=(), bleed=0, grid="", drop=(), styles=STYLES) -> bytes:
    """``spreads``: each spread's inner XML. ``stories``: id → inner XML."""
    stories = stories or {}
    files = {
        "Resources/Styles.xml": styles, "Resources/Graphic.xml": GRAPHIC, "Resources/Fonts.xml": FONTS,
        "Resources/Preferences.xml": '<Preferences><DocumentPreference FacingPages="false"' + attrs(**{
            f"DocumentBleed{s}Offset": bleed for s in ("Top", "Bottom", "InsideOrLeft", "OutsideOrRight")
        }) + f"/>{grid}</Preferences>",
    }
    for i, s in enumerate(spreads):
        files[f"Spreads/Spread_{i}.xml"] = f'<Spread Self="s{i}">{s}</Spread>'
    for name, m in dict(masters).items():
        files[f"MasterSpreads/MasterSpread_{name}.xml"] = f'<MasterSpread Self="{name}">{m}</MasterSpread>'
    for name, s in stories.items():
        files[f"Stories/Story_{name}.xml"] = f'<Story><Story Self="{name}">{s}</Story></Story>'
    tags = "".join(f'<{n.split("/")[0].rstrip("s") if not n.startswith("Stories") else "Story"} src="{n}"/>'
                   for n in files if not n.startswith("Resources"))
    files["designmap.xml"] = "<Document>" + "".join(f"<Layer{attrs(**kw)}/>" for kw in layers) + tags + "</Document>"
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name, xml in files.items():
            if name not in drop:
                z.writestr(name, '<?xml version="1.0" encoding="UTF-8"?>\n' + xml)
    return out.getvalue()


def zipped(files: dict[str, bytes]) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(name, data)
    return out.getvalue()


CARD_FRAME = (10, 10, 190, 60)
LOGO = shape("logo", (10, 70, 60, 90), fill="Swatch/None", inner=(
    '<EPS Self="e" ItemTransform="1 0 0 1 0 0"><Properties><GraphicBounds Left="10" Top="70" Right="60" '
    'Bottom="90"/></Properties><Link Self="l" LinkResourceURI="file:C:/Users/x/Links/Logo%20A.eps"/></EPS>'))
CARD_STORY = para(run(content("Jane Doe") + "<Br/>"), run(content("555-0100"), PointSize=8),
                  AppliedParagraphStyle="ParagraphStyle/Base")


def card(logo=True, text=CARD_STORY, **kw) -> bytes:
    """A one-page card: a red bar, two text lines, and (optionally) a linked logo nobody supplied."""
    return build([page(y=0) + shape("bar", (0, 0, 8, 100)) + (LOGO if logo else "")
                  + frame("t", "a", CARD_FRAME)], {"a": text}, **kw)
