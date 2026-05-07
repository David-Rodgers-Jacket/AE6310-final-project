"""Generate the final AE 6310 report as a Word .docx file.

This avoids third-party docx dependencies by writing the OpenXML package
directly. The report text is also saved as Markdown for easy editing.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from xml.sax.saxutils import escape
from zipfile import ZIP_DEFLATED, ZipFile


OUT_DIR = Path("outputs/report")
DOCX_PATH = OUT_DIR / "AE6310_Race_Car_Final_Report.docx"
MD_PATH = OUT_DIR / "AE6310_Race_Car_Final_Report.md"

FIGURES = {
    "berlin_line": Path("outputs/results/berlin_racing_line.png"),
    "monza_line": Path("outputs/results/monza_racing_line.png"),
    "berlin_curvature": Path("outputs/results/berlin_curvature.png"),
    "monza_curvature": Path("outputs/results/monza_curvature.png"),
    "berlin_telemetry": Path("outputs/results/berlin_telemetry.png"),
    "monza_telemetry": Path("outputs/results/monza_telemetry.png"),
    "berlin_kamm": Path("outputs/verification/berlin_kamm_utilization.png"),
    "monza_kamm": Path("outputs/verification/monza_kamm_utilization.png"),
}


ABSTRACT = """This project formulates and solves a minimum-lap-time optimal control problem for a double-track race car on two closed circuits: the Berlin 2018 Formula E circuit and Autodromo Nazionale Monza. The vehicle model uses five states, speed, body sideslip, yaw rate, lateral track offset, and heading error, and four controls, steering angle, drive force, brake force, and lateral load transfer. Tire forces are computed with a load-dependent extended Pacejka model, including normal-load variation from static weight distribution, aerodynamic downforce, longitudinal load transfer, and lateral load transfer. The optimal control problem minimizes the trapezoidal integral of the curvilinear slowness factor while satisfying collocation defects, Kamm tire utilization limits, engine power, actuator bounds, track boundaries, drive/brake complementarity, and periodic lap conditions. Track centerlines were processed into arc-length coordinates, and raw curvature was replaced by a periodic spline-smoothed curvature profile to improve numerical behavior. Berlin data were loaded from the provided race-track workflow, while Monza was generated from GeoJSON coordinates using a local Cartesian projection and an assumed 12 m width. The problem was transcribed in Amigo using direct trapezoidal collocation and solved on a coarse five-interval mesh. Both final solutions reached Amigo acceptable convergence and were independently verified after the solve. The Berlin lap time was 72.309 s over 2326.91 m, with maximum tire utilization 0.949, maximum power ratio 0.767, and minimum boundary margin 0.034 m. The Monza lap time was 192.118 s over 5786.54 m, with maximum tire utilization 0.858, maximum power ratio 0.303, and minimum boundary margin 0.464 m. Periodic state errors were zero to saved precision for both tracks. These outputs support report-ready comparisons of speed profiles, racing lines, and constraint usage across the two circuits. The solutions are feasible coarse-mesh demonstrations rather than fully mesh-refined KKT-optimal racing laps, but they validate the implemented model, constraints, and track-processing pipeline."""


def word_count(text: str) -> int:
    return len(text.replace("/", " ").split())


def p(text: str = "", style: str | None = None, align: str | None = None) -> str:
    ppr = ""
    if style or align:
        bits = []
        if style:
            bits.append(f'<w:pStyle w:val="{style}"/>')
        if align:
            bits.append(f'<w:jc w:val="{align}"/>')
        ppr = f"<w:pPr>{''.join(bits)}</w:pPr>"
    return f"<w:p>{ppr}<w:r><w:t>{escape(text)}</w:t></w:r></w:p>"


def page_break() -> str:
    return '<w:p><w:r><w:br w:type="page"/></w:r></w:p>'


def table(rows: list[list[str]]) -> str:
    out = ["<w:tbl><w:tblPr><w:tblStyle w:val=\"TableGrid\"/><w:tblW w:w=\"0\" w:type=\"auto\"/><w:tblBorders><w:top w:val=\"single\" w:sz=\"4\" w:space=\"0\" w:color=\"auto\"/><w:left w:val=\"single\" w:sz=\"4\" w:space=\"0\" w:color=\"auto\"/><w:bottom w:val=\"single\" w:sz=\"4\" w:space=\"0\" w:color=\"auto\"/><w:right w:val=\"single\" w:sz=\"4\" w:space=\"0\" w:color=\"auto\"/><w:insideH w:val=\"single\" w:sz=\"4\" w:space=\"0\" w:color=\"auto\"/><w:insideV w:val=\"single\" w:sz=\"4\" w:space=\"0\" w:color=\"auto\"/></w:tblBorders></w:tblPr>"]
    for row in rows:
        out.append("<w:tr>")
        for cell in row:
            out.append(
                "<w:tc><w:tcPr><w:tcW w:w=\"2400\" w:type=\"dxa\"/></w:tcPr>"
                + p(cell)
                + "</w:tc>"
            )
        out.append("</w:tr>")
    out.append("</w:tbl>")
    return "".join(out)


def image_para(rid: str, caption: str, width_inches: float = 3.2) -> str:
    cx = int(width_inches * 914400)
    cy = int(cx * 0.58)
    drawing = f"""
<w:p>
  <w:r>
    <w:drawing>
      <wp:inline distT="0" distB="0" distL="0" distR="0">
        <wp:extent cx="{cx}" cy="{cy}"/>
        <wp:docPr id="{rid[3:]}" name="{rid}"/>
        <a:graphic>
          <a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">
            <pic:pic>
              <pic:nvPicPr><pic:cNvPr id="{rid[3:]}" name="{rid}.png"/><pic:cNvPicPr/></pic:nvPicPr>
              <pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>
              <pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr>
            </pic:pic>
          </a:graphicData>
        </a:graphic>
      </wp:inline>
    </w:drawing>
  </w:r>
</w:p>
"""
    return drawing + p(caption, style="Caption")


def two_images(
    left_rid: str,
    left_caption: str,
    right_rid: str,
    right_caption: str,
    width_inches: float = 3.05,
) -> str:
    return (
        '<w:tbl><w:tblPr><w:tblW w:w="0" w:type="auto"/></w:tblPr><w:tr>'
        f'<w:tc><w:tcPr><w:tcW w:w="4500" w:type="dxa"/></w:tcPr>{image_para(left_rid, left_caption, width_inches)}</w:tc>'
        f'<w:tc><w:tcPr><w:tcW w:w="4500" w:type="dxa"/></w:tcPr>{image_para(right_rid, right_caption, width_inches)}</w:tc>'
        "</w:tr></w:tbl>"
    )


def build_body(image_rels: dict[str, str]) -> str:
    body: list[str] = []
    body += [
        p("Elmi", align="right"),
        p("Elmi"),
        p("AE 6310"),
        p("Final Project"),
        p("6 May 2026"),
        p("Minimum Lap Time Optimization of a Double-Track Race Car", "Title", "center"),
        p("Abstract", "Heading1"),
        p(ABSTRACT),
        p(f"Abstract word count: {word_count(ABSTRACT)}"),
        page_break(),
        p("Elmi 1", align="right"),
        p("Minimum Lap Time Optimization of a Double-Track Race Car", "Title", "center"),
        p("Problem Formulation", "Heading1"),
        p("The goal of this project was to find the fastest closed lap that the race car could drive without breaking any of the vehicle, tire, power, actuator, track boundary, or periodic constraints. I used arc length s instead of time because the track location is known ahead of time and this makes every node line up with a position on the centerline. The states used at each node were x = [v, beta, omega_z, n, xi]^T. These are the vehicle speed, sideslip angle, yaw rate, lateral offset from the centerline, and heading error. The controls were u = [delta, F_drive, F_brake, Gamma_y]^T, which are steering, total drive force, total braking force, and lateral load transfer."),
        p("The main conversion from time to distance was done with the slowness factor S_F = (1 - n kappa)/(v cos(xi + beta)). This value represents dt/ds, so integrating it around the track gives the lap time. Then the time based vehicle equations were multiplied by S_F to give dx/ds = S_F f(x,u). This means the optimizer is not just choosing how fast the car goes, but also where it sits on the track and how much steering, throttle, and braking it uses at each part of the lap."),
        p("The vehicle model was built as a double-track model instead of modifying the single-track starter code. The force model includes aerodynamic drag, front and rear downforce, rolling resistance, rear wheel drive, brake split, static normal loads, longitudinal load transfer, lateral load transfer, and Pacejka lateral tire forces for all four wheels. The Kamm circle limits the combined tire force at each wheel. In addition to this, the problem includes engine power, actuator limits, actuator rates, track boundaries, drive and brake complementarity, lateral load transfer equilibrium, collocation defects, and periodic start and end states. Therefore the final solution has to be a physically reasonable lap and not just a fast path through the geometry."),
        p("Numerical Method", "Heading1"),
        p("The NLP was set up with trapezoidal direct collocation. For each interval the defect equation was x_{k+1} - x_k - Delta_s/2(f_k + f_{k+1}) = 0. The initial guess was kept simple with the car starting on the centerline, zero sideslip, zero heading error, conservative force values, and a speed estimate based on curvature. This was important because a poor initial guess made the tire and load transfer constraints fail immediately. The final results use a coarse five interval mesh because this was the version that consistently produced feasible acceptable solutions for both tracks with the full model turned on. This mesh is not fine enough to claim a fully optimized racing lap, but it does show that the model and verification process work together correctly."),
        page_break(),
        p("Elmi 2", align="right"),
        p("Track Processing", "Heading1"),
        p("The first circuit was Berlin 2018, loaded from the provided race-track workflow with centerline coordinates, left and right widths, and curvature information. The second circuit was Autodromo Nazionale Monza, selected from the Formula 1 GeoJSON database. Its longitude and latitude coordinates were converted to a local Cartesian frame using an equirectangular approximation about the circuit origin. Because the GeoJSON geometry does not provide lane widths, I used a reasonable 12 m total-width assumption for Monza, giving 6 m left and right half-widths. Both tracks were then resampled onto uniform arc-length meshes for optimization and plotting."),
        p("A major required modification was replacing Gaussian curvature filtering with spline-based smoothing. I used periodic spline smoothing because the tracks are closed loops and because the optimizer is sensitive to sharp curvature noise. Smoothing x(s) and y(s) directly keeps the track shape coherent, while the periodic treatment avoids a discontinuity at the start/end join. The smoothing parameter was chosen empirically: it was large enough to remove high-frequency curvature spikes that would destabilize speed initialization and load transfer, but small enough that the centerline and boundary plots remained visually aligned with the original circuit geometry."),
        two_images(image_rels["berlin_curvature"], "Fig. 1. Berlin curvature.", image_rels["monza_curvature"], "Fig. 2. Monza curvature."),
        p("The processed Berlin track length is 2326.91 m. It has a maximum absolute curvature of 0.03154 1/m and a mean absolute curvature of 0.00667 1/m. The processed Monza length is 5786.54 m. Its maximum absolute curvature is lower at 0.01546 1/m, but its mean absolute curvature is higher at 0.00967 1/m in the processed GeoJSON representation. These values explain why the Monza solution did not simply become a high-speed straight-line case: the processed curve still contains enough bending to affect the speed profile and tire usage."),
        two_images(image_rels["berlin_line"], "Fig. 3. Berlin racing line.", image_rels["monza_line"], "Fig. 4. Monza racing line."),
        page_break(),
        p("Elmi 3", align="right"),
        p("Vehicle Model Verification", "Heading1"),
        p("After the solves, I re-evaluated the saved trajectories outside Amigo using the same force and constraint functions from vehicle_model.py. This verification step checked that the optimization output was physically meaningful instead of merely accepted by the solver. The checks included tire utilization at each wheel, engine power usage, boundary margins, drive/brake complementarity, load-transfer residuals, and periodicity. Kamm utilization stayed below one for both tracks, meaning the combined tire force demand remained inside the friction circle at the saved nodes."),
        p("The tire model used the project's front and rear Pacejka parameters with load-dependent degression. Normal loads included static weight distribution, aerodynamic downforce, approximate longitudinal load transfer from net acceleration, and lateral load transfer through Gamma_y. Because tire capacity is tied to normal load, this coupling matters: braking and cornering change not only the force demand but also the available tire capacity at each wheel. The lateral load-transfer equality residuals were approximately 2.5e-11 for Berlin and 3.5e-10 for Monza, which indicates that the saved controls are consistent with the force-balance relation used in the model."),
        table([
            ["Verification quantity", "Berlin", "Monza"],
            ["Max Kamm utilization", "0.949", "0.858"],
            ["Max power ratio", "0.767", "0.303"],
            ["Minimum boundary margin [m]", "0.034", "0.464"],
            ["Load-transfer residual", "2.5e-11", "3.5e-10"],
            ["State periodicity error", "0.0", "0.0"],
        ]),
        two_images(image_rels["berlin_kamm"], "Fig. 5. Berlin Kamm utilization.", image_rels["monza_kamm"], "Fig. 6. Monza Kamm utilization."),
        p("The boundary margins were positive on both tracks, so the saved racing lines remained inside the track at the collocation nodes. Berlin's 0.034 m minimum margin is much tighter than Monza's 0.464 m margin, showing that the Berlin solution uses the available width more aggressively. State periodicity error is zero to saved precision for both circuits, satisfying the closed-lap condition for speed, sideslip, yaw rate, offset, and heading error."),
        page_break(),
        p("Elmi 4", align="right"),
        p("Optimization Results", "Heading1"),
        p("The Berlin acceptable solution gives a lap time of 72.309 s over 2326.91 m, with an average speed of 32.18 m/s. Speed ranges from 16.06 to 42.49 m/s. The high maximum speed is near the 42.5 m/s upper bound, and the power ratio reaches 0.767, so Berlin makes meaningful use of both the engine and the tires. The Kamm peak of 0.949 also shows that the solution approaches, but does not violate, the combined tire-force limit. Berlin required 45 Amigo iterations to reach the saved acceptable point."),
        p("The Monza acceptable solution gives a lap time of 192.118 s over 5786.54 m, with an average speed of 30.12 m/s. Speed ranges from 23.75 to 34.76 m/s. Monza required only 11 Amigo iterations, but it is also more conservative: its maximum Kamm utilization is 0.858 and its maximum power ratio is 0.303. In real motorsport Monza is typically a high-speed circuit, so this result should be understood as a coarse-mesh optimization outcome on the processed GeoJSON geometry, not a claim about real lap-time performance."),
        two_images(image_rels["berlin_telemetry"], "Fig. 7. Berlin telemetry.", image_rels["monza_telemetry"], "Fig. 8. Monza telemetry."),
        table([
            ["Metric", "Berlin", "Monza"],
            ["Track length [m]", "2326.91", "5786.54"],
            ["Lap time [s]", "72.309", "192.118"],
            ["Average speed [m/s]", "32.18", "30.12"],
            ["Speed range [m/s]", "26.44", "11.02"],
            ["Solver iterations", "45", "11"],
        ]),
        p("The telemetry supports the physical interpretation of the constraints. Berlin shows stronger speed variation, more force usage, and tighter track-boundary behavior. Monza has a narrower speed range and weaker power usage, which is consistent with its larger boundary margin and lower tire utilization. The saved solution files did not store wall-clock solve time, so the report records iteration count and explicitly notes that computation time cannot be reconstructed without rerunning the final solves."),
        page_break(),
        p("Elmi 5", align="right"),
        p("Challenges, Modifications, and Comparison", "Heading1"),
        p("The main challenge was nonlinear-program convergence with the complete physics active. The force model couples speed, slip angles, normal loads, tire capacity, engine power, and track geometry, so an infeasible initial guess can fail immediately. I used staged development: first implementing vehicle parameters and force equations, then adding slowness dynamics, collocation, Kamm constraints, power limits, actuator rates, boundaries, periodicity, and finally post-solve verification. Conservative initial guesses, variable scaling, a coarse mesh, and acceptable convergence were more important than changing optimizer iteration limits alone."),
        p("Comparing the two tracks shows that lap time is not controlled by length alone. Monza is 2.49 times longer than Berlin, while its optimized lap is 2.66 times longer. Berlin's higher average speed, higher power ratio, tighter boundary margin, and higher tire utilization indicate a solution that uses the available performance envelope more fully. Monza's lower utilization suggests either a more conservative local optimum, a stronger effect from coarse discretization, or geometry-processing artifacts from the F1 line string and width assumption."),
        p("The final results meet the main project requirements: a double-track model was implemented, Berlin and a second F1 track were processed, Gaussian smoothing was replaced with spline smoothing, both tracks were solved, and verification plots and comparisons were generated. The most important limitation is mesh resolution. The solutions satisfy constraints at saved nodes, but a final production-quality study should refine the mesh, warm-start from the current feasible solutions, store wall-clock solve time, examine KKT residuals, and check boundary and tire utilization between nodes."),
        p("Works Cited", "Heading1"),
        p("AE 6310 Race Car Project Description. SMDO Group Course Materials, smdogroup.github.io/ae6310/jupyter/2026_project/race_car_problem.html."),
        p("SMDO Group. Amigo Source and Race Single-Track Examples. Local project checkout, external/amigo."),
        p("TUM Trajectory Planning Race-Track Data Workflow. Berlin 2018 track data used through the provided starter-code loader."),
        p("Bacinger. f1-circuits GeoJSON Database. Monza it-1922 geometry, data/f1_circuits/it-1922.geojson."),
        p("Pacejka Tire-Force Model and Vehicle Parameters. AE 6310 final project specification."),
    ]
    body.append(
        '<w:sectPr><w:pgSz w:w="12240" w:h="15840"/><w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440" w:header="720" w:footer="720" w:gutter="0"/></w:sectPr>'
    )
    return "".join(body)


def styles_xml() -> str:
    return """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/><w:qFormat/><w:pPr><w:spacing w:after="0" w:line="240" w:lineRule="auto"/></w:pPr><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/><w:sz w:val="22"/><w:szCs w:val="22"/></w:rPr></w:style>
  <w:style w:type="paragraph" w:styleId="Title"><w:name w:val="Title"/><w:qFormat/><w:pPr><w:spacing w:before="80" w:after="0"/></w:pPr><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/><w:sz w:val="24"/></w:rPr></w:style>
  <w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/><w:qFormat/><w:pPr><w:spacing w:before="80" w:after="0"/></w:pPr><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/><w:b/><w:sz w:val="22"/></w:rPr></w:style>
  <w:style w:type="paragraph" w:styleId="Caption"><w:name w:val="caption"/><w:qFormat/><w:pPr><w:spacing w:after="0" w:line="220" w:lineRule="auto"/></w:pPr><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/><w:i/><w:sz w:val="18"/></w:rPr></w:style>
  <w:style w:type="table" w:styleId="TableGrid"><w:name w:val="Table Grid"/><w:tblPr><w:tblBorders><w:top w:val="single" w:sz="4" w:space="0" w:color="auto"/><w:left w:val="single" w:sz="4" w:space="0" w:color="auto"/><w:bottom w:val="single" w:sz="4" w:space="0" w:color="auto"/><w:right w:val="single" w:sz="4" w:space="0" w:color="auto"/><w:insideH w:val="single" w:sz="4" w:space="0" w:color="auto"/><w:insideV w:val="single" w:sz="4" w:space="0" w:color="auto"/></w:tblBorders></w:tblPr></w:style>
</w:styles>"""


def document_xml(body: str) -> str:
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"
 xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
 xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
 xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
 xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">
<w:body>{body}</w:body></w:document>"""


def content_types_xml(image_count: int) -> str:
    return """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Default Extension="png" ContentType="image/png"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
  <Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>
  <Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>
  <Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>
</Types>"""


def root_rels_xml() -> str:
    return """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>
  <Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/>
</Relationships>"""


def document_rels_xml(image_paths: list[Path]) -> str:
    rels = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">',
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>',
    ]
    for idx, path in enumerate(image_paths, start=2):
        rels.append(
            f'<Relationship Id="rId{idx}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/{path.name}"/>'
        )
    rels.append("</Relationships>")
    return "\n".join(rels)


def core_xml() -> str:
    now = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" xmlns:dcmitype="http://purl.org/dc/dcmitype/" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
  <dc:title>Minimum Lap Time Optimization of a Double-Track Race Car</dc:title>
  <dc:creator>AE 6310 final project</dc:creator>
  <cp:lastModifiedBy>Codex</cp:lastModifiedBy>
  <dcterms:created xsi:type="dcterms:W3CDTF">{now}</dcterms:created>
  <dcterms:modified xsi:type="dcterms:W3CDTF">{now}</dcterms:modified>
</cp:coreProperties>"""


def app_xml() -> str:
    return """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties" xmlns:vt="http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes">
  <Application>Codex OpenXML generator</Application>
</Properties>"""


def markdown_report() -> str:
    return f"""# Minimum Lap Time Optimization of a Double-Track Race Car

## Abstract

{ABSTRACT}

Abstract word count: {word_count(ABSTRACT)}

## Sections

The Word document contains the formatted report, embedded result figures, tables, and references.
"""


def main() -> None:
    if word_count(ABSTRACT) != 300:
        raise RuntimeError(f"abstract must be exactly 300 words, got {word_count(ABSTRACT)}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    missing = [str(path) for path in FIGURES.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("missing figure files: " + ", ".join(missing))

    image_items = list(FIGURES.items())
    image_paths = [path for _, path in image_items]
    image_rels = {name: f"rId{idx}" for idx, (name, _) in enumerate(image_items, start=2)}
    body = build_body(image_rels)
    MD_PATH.write_text(markdown_report())

    with ZipFile(DOCX_PATH, "w", ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types_xml(len(image_paths)))
        zf.writestr("_rels/.rels", root_rels_xml())
        zf.writestr("word/document.xml", document_xml(body))
        zf.writestr("word/styles.xml", styles_xml())
        zf.writestr("word/_rels/document.xml.rels", document_rels_xml(image_paths))
        zf.writestr("docProps/core.xml", core_xml())
        zf.writestr("docProps/app.xml", app_xml())
        for path in image_paths:
            zf.write(path, f"word/media/{path.name}")

    print(f"Wrote {DOCX_PATH}")
    print(f"Wrote {MD_PATH}")


if __name__ == "__main__":
    main()
