"""Visualisasi dan tampilan tabel.
Ekstrak fungsi asli notebook, bukan implementasi baru.
Panggil install(namespace) setelah konfigurasi/dependensi tersedia.
"""

SOURCE = r'''# Source: notebook cell 3, zero-based
def style_tabel(frame, digits=4, full_width=False, hide_range_index=True):
    width_css = "width: 100%;" if full_width else "width: auto; max-width: 100%;"
    styled = (
        frame.round(digits)
        .style
        .format(precision=digits, na_rep="")
        .set_table_attributes(
            f'style="border-collapse: collapse; font-family: system-ui, sans-serif; font-size: 13px; margin: 4px 0; {width_css}"'
        )
        .set_table_styles([
            {"selector": "th, td", "props": [
                ("border", "1px solid #5c5f66"),
                ("padding", "8px 12px"),
                ("text-align", "left"),
                ("vertical-align", "top"),
                ("white-space", "normal"),
            ]},
            {"selector": "thead th", "props": [
                ("background-color", "#2b2d30"),
                ("color", "#e6e6e6"),
                ("font-weight", "600"),
                ("text-align", "center"),
                ("border-bottom", "2px solid #8c9099"),
                ("white-space", "nowrap"),
            ]},
            {"selector": "tbody th", "props": [
                ("background-color", "#232528"),
                ("color", "#b8bcc4"),
                ("font-weight", "600"),
                ("text-align", "center"),
            ]},
            {"selector": "tbody tr:nth-child(odd) td", "props": [
                ("background-color", "#1f2023"),
                ("color", "#d4d4d8"),
            ]},
            {"selector": "tbody tr:nth-child(even) td", "props": [
                ("background-color", "#25262a"),
                ("color", "#d4d4d8"),
            ]},
            {"selector": "tbody tr:hover td", "props": [
                ("background-color", "#32343a"),
            ]},
        ])
    )
    if hide_range_index and isinstance(frame.index, pd.RangeIndex):
        styled = styled.hide(axis="index")
    return styled

def table(name, frame, show=True, digits=4):
    TABLES[name] = frame.copy()
    if show:
        display(style_tabel(frame, digits=digits))
        display(HTML("<div style='height: 24px;'></div>"))
    return frame

def figure(name, fig):
    fig.patch.set_facecolor("white")
    fig.patch.set_edgecolor("#111111")
    fig.patch.set_linewidth(2.5)
    fig.tight_layout(pad=1.5)
    path = FIGURES / (name + ".png")
    fig.savefig(path, dpi=135, bbox_inches="tight",
                pad_inches=0.15, facecolor="white", edgecolor="#111111")
    # Pastikan outline terlihat pada seluruh tepi PNG, termasuk setelah tight crop.
    with PILImage.open(path) as img:
        outlined = ImageOps.expand(img.convert("RGB"), border=4, fill="#111111")
    outlined.save(path, dpi=(135, 135))
    plt.close(fig)
    display(DisplayImage(filename=str(path)))
    display(HTML("<div style='height: 24px;'></div>"))

def note(s):
    display(Markdown(s))
    display(HTML("<div style='height: 24px;'></div>"))'''

def install(namespace):
    exec(compile(SOURCE, __file__, "exec"), namespace)
    return namespace
