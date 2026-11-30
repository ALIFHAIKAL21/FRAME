"""
Bundle FRAME Tablet Edition into a 100% Single Self-Contained HTML File.
Zero Server, Zero APK, Zero Security Warnings, Zero Play Protect issues.
Tapping the file on any tablet opens it immediately in Chrome/Samsung Internet!
"""

import pathlib

project_root = pathlib.Path(r"c:\Ngoding\xau_deep_sniper")
www_dir = project_root / "src" / "frame_tablet" / "www"
out_html = project_root / "FRAME_Tablet_Standalone.html"

def bundle():
    print("Bundling single self-contained HTML workstation...")
    index_html = (www_dir / "index.html").read_text(encoding="utf-8")
    css_text = (www_dir / "css" / "styles.css").read_text(encoding="utf-8")
    lw_charts_js = (www_dir / "js" / "lightweight-charts.standalone.production.js").read_text(encoding="utf-8")
    data_js = (www_dir / "data" / "xauusd_tablet_data.js").read_text(encoding="utf-8")
    advisor_js = (www_dir / "js" / "advisor.js").read_text(encoding="utf-8")
    engine_js = (www_dir / "js" / "backtest-engine.js").read_text(encoding="utf-8")
    app_js = (www_dir / "js" / "app.js").read_text(encoding="utf-8")

    # Replace CSS link with inline style
    html = index_html.replace(
        '<link rel="stylesheet" href="css/styles.css">',
        f'<style>\n{css_text}\n</style>'
    )

    # Remove external script tags and insert all inlined scripts
    scripts_to_remove = [
        '<script src="js/lightweight-charts.standalone.production.js"></script>',
        '<script src="data/xauusd_tablet_data.js"></script>',
        '<script src="js/advisor.js"></script>',
        '<script src="js/backtest-engine.js"></script>',
        '<script src="js/app.js"></script>'
    ]

    for s in scripts_to_remove:
        html = html.replace(s, '')

    combined_scripts = f"""
    <script>
    /* Lightweight Charts */
    {lw_charts_js}
    </script>
    <script>
    /* Precomputed AI Data & Signals (44k bars) */
    {data_js}
    </script>
    <script>
    /* Sniper Entry Advisor */
    {advisor_js}
    </script>
    <script>
    /* Causal Backtest Engine */
    {engine_js}
    </script>
    <script>
    /* App Controller */
    {app_js}
    </script>
    """

    html = html.replace('</body>', f'{combined_scripts}\n</body>')

    out_html.write_text(html, encoding="utf-8")
    mb_size = out_html.stat().st_size / (1024 * 1024)
    print(f"Successfully generated: {out_html}")
    print(f"File Size: {mb_size:.2f} MB")

if __name__ == "__main__":
    bundle()

