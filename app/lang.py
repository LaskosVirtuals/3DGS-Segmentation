"""The server's messages in Finnish or English.

The code holds the English text and asks for it with tr(lang, "text {value}", value=...); FI maps
each English text to its Finnish one (a text FI lacks stays English). The language is the
setting "language" of app_data/settings.json ("en" by default), chosen with Eng / Fin in the top bar;
the page's own texts are in static/fi.js. The scripts' output in the log stays English.
"""

LANGS = ("fi", "en")

FI = {
    # what runs (pipeline.MODES)
    "PLY + RealityScan camera path + photos": "PLY + RealityScan-kamerapolku + kuvat",
    "PLY + COLMAP camera path + photos": "PLY + COLMAP-kamerapolku + kuvat",
    "PLY + COLMAP camera path (renders from the real camera positions)": "PLY + COLMAP-kamerapolku (renderöinnit todellisista kamerasijainneista)",
    "PLY only (virtual cameras)": "Pelkkä PLY (virtuaalikamerat)",
    "Photos without a camera path (not supported)": "Kuvat ilman kamerapolkua (ei tuettu)",
    "RealityScan camera path without photos (not supported: the photos are needed to align it with the splat)":
        "RealityScan-kamerapolku ilman kuvia (ei tuettu: kuvia tarvitaan kamerapolun kohdistamiseen splatiin)",
    # projects and presets
    "New project": "Uusi projekti",
    "no splat yet": "ei vielä splatia",
    "Default (5 classes)": "Oletus (5 luokkaa)",
    "Aerial": "Ilmakuvaus",
    "Street detailed": "Katutaso, tarkka",
    "Vegetation split": "Kasvillisuus eriteltynä",
    "give the preset a name": "anna esiasetukselle nimi",
    "only presets you saved can be deleted": "vain itse tallennettuja esiasetuksia voi poistaa",
    "{path}: file not found": "{path}: tiedostoa ei löydy",
    "could not unpack the .sog": ".sog-tiedoston purku ei onnistunut",
    # steps
    "Unpack the .sog to a .ply": "Pura .sog .ply-tiedostoksi",
    "Import RealityScan cameras, undistort photos": "Tuo RealityScan-kamerat, oikaise kuvien vääristymät",
    "SAM 3 on the photos": "SAM 3 valokuville",
    "Lift labels to the Gaussians": "Siirrä luokat gausseille",
    "Render from the real camera positions, SAM 3 on the renders": "Renderöi todellisista kamerasijainneista, SAM 3 renderöinneille",
    "Render virtual views, SAM 3 on the renders": "Renderöi virtuaalinäkymät, SAM 3 renderöinneille",
    "Count objects ({names})": "Laske kohteet ({names})",
    "Build the 3D viewer": "Tee 3D-katselin",
    "Export PLY files": "Vie PLY-tiedostot",
    "add a splat (.ply or .sog) first": "lisää ensin splat (.ply tai .sog)",
    "nothing is chosen to export: tick Separate .ply or One .ply": "vietävää ei ole valittu: valitse Erilliset .ply-tiedostot tai Yksi .ply",
    "nothing to export yet: run the pipeline first": "ei vielä vietävää: tee ensin ajo",
    "{path} is not there": "{path} ei ole olemassa",
    "cameras and {n} undistorted photos already imported (delete rs_import/ to redo)":
        "kamerat ja {n} oikaistua kuvaa on jo tuotu (poista rs_import/, jos haluat tuoda uudelleen)",
    # input checks
    "{label}: file not found": "{label}: tiedostoa ei löydy",
    "{label}: folder not found": "{label}: kansiota ei löydy",
    "Photo folder": "Kuvakansio",
    "RealityScan camera CSV": "RealityScanin kamera-CSV",
    "RealityScan sparse point cloud (.ply)": "RealityScanin harva pistepilvi (.ply)",
    "add a splat (.ply or .sog)": "lisää splat (.ply tai .sog)",
    "file not found": "tiedostoa ei löydy",
    "{n} Gaussians, {gb} GB .sog (unpacked to a .ply to work on)": "{n} gaussia, {gb} Gt .sog (puretaan .ply-tiedostoksi käsittelyä varten)",
    "not a .sog splat (no meta.json with a count in it)": "ei ole .sog-splat (ei meta.json-tiedostoa, jossa on gaussien määrä)",
    "{n} Gaussians, {gb} GB": "{n} gaussia, {gb} Gt",
    "not a .ply with vertices": "ei ole .ply-tiedosto, jossa on pisteitä",
    "{n} photos": "{n} kuvaa",
    "{n} photos (must be the undistorted images the COLMAP model refers to)": "{n} kuvaa (oltava ne oikaistut kuvat, joihin COLMAP-malli viittaa)",
    "RealityScan CSV, {n} cameras": "RealityScan-CSV, {n} kameraa",
    "{n} points": "{n} pistettä",
    "COLMAP model in {path}": "COLMAP-malli kansiossa {path}",
    "not a COLMAP model: need cameras and images .bin or .txt": "ei ole COLMAP-malli: tarvitaan cameras ja images (.bin tai .txt)",
    "the camera path and photos are used for all {n} splats: they must be the same scene in the same coordinates":
        "kamerapolkua ja kuvia käytetään kaikille {n} splatille: niiden on oltava sama kohde samassa koordinaatistossa",
    "the camera path is used for all {n} splats: they must be the same scene in the same coordinates":
        "kamerapolkua käytetään kaikille {n} splatille: niiden on oltava sama kohde samassa koordinaatistossa",
    "SAM 3 checkpoint not set: choose the sam3.pt file in the settings (the gear button)":
        "SAM 3 -mallitiedostoa ei ole asetettu: valitse sam3.pt asetuksista (ratas-painike)",
    "SAM 3 checkpoint found: {path}": "SAM 3 -mallitiedosto löytyi: {path}",
    "SAM 3 checkpoint missing: {path}": "SAM 3 -mallitiedosto puuttuu: {path}",
    "{drive} is not there: the outputs cannot be written": "{drive} ei ole käytettävissä: tuloksia ei voi kirjoittaa",
    "{gb} GB free on {drive}": "{gb} Gt vapaana asemalla {drive}",
    "{gb} GB free on {drive} (a run needs ~5-20 GB per splat)": "{gb} Gt vapaana asemalla {drive} (ajo tarvitsee noin 5–20 Gt splatia kohden)",
    # server
    "project already has a job queued: {title}": "projektilla on jo ajo jonossa: {title}",
    "project already has a job running: {title}": "projektilla on jo ajo käynnissä: {title}",
    "Run pipeline": "Ajo",
    "this project has no such splat": "tässä projektissa ei ole sellaista splatia",
    "add a splat (.ply) first": "lisää ensin splat (.ply)",
    "this camera has no photo": "tällä kameralla ei ole kuvaa",
    "the image could not be encoded": "kuvaa ei voitu koodata",
    "the RealityScan cameras need the camera CSV, the sparse point cloud and the photos": "RealityScan-kamerat tarvitsevat kamera-CSV:n, harvan pistepilven ja kuvat",
    "{path}: no cameras in the CSV": "{path}: CSV:ssä ei ole kameroita",
    "none of the photos of the camera CSV are in {path}": "yhtäkään kamera-CSV:n kuvaa ei ole kansiossa {path}",
    "Placed from the sparse point cloud: they can be tens of metres off until the first run calibrates them.":
        "Sijoitettu harvan pistepilven mukaan: ne voivat olla kymmeniä metrejä sivussa, kunnes ensimmäinen ajo kalibroi ne.",
    "The camera view is paused while the pipeline runs: the GPU is busy.": "Kameranäkymä on tauolla ajon aikana: GPU on varattu.",
    "no such view": "näkymää ei ole",
    "SAM 3 checkpoint not set (see the settings)": "SAM 3 -mallitiedostoa ei ole asetettu (katso asetukset)",
    "SAM 3 checkpoint missing: {path} (see the settings)": "SAM 3 -mallitiedosto puuttuu: {path} (katso asetukset)",
    "no classes to detect": "ei luokkia tunnistettavaksi",
    "the camera view could not be rendered ({why}); see app_data/render_worker.log": "kameranäkymää ei voitu renderöidä ({why}); katso app_data/render_worker.log",
    "the render helper stopped": "renderöinnin apuprosessi pysähtyi",
    "not enough free GPU memory for this (another program is using the GPU)": "GPU-muisti ei riitä tähän (toinen ohjelma käyttää GPU:ta)",
    "unknown project {id}": "tuntematon projekti {id}",
    "{name} is not a Gaussian splat PLY (no opacity or scale properties)": "{name} ei ole Gaussian splat -PLY (ei opacity- eikä scale-ominaisuuksia)",
    "no aerial cameras for this splat: {why}": "tälle splatille ei saada ilmakuvauskameroita: {why}",
    "no street cameras for this splat: {why}": "tälle splatille ei saada katutason kameroita: {why}",
    # the minimum masked cover tried on the last run (cover.py)
    "No run of this splat yet: the preview shows after the first run, from the votes it saves.":
        "Tätä splatia ei ole vielä ajettu: esikatselu näkyy ensimmäisen ajon jälkeen sen tallentamista äänistä.",
    "The run has no kNN graph (knn16.npy): run the pipeline again.": "Ajolla ei ole kNN-verkkoa (knn16.npy): aja putki uudelleen.",
    "The run's votes and its kNN graph are of different splats: run the pipeline again.":
        "Ajon äänet ja sen kNN-verkko ovat eri splateista: aja putki uudelleen.",
    "The splat has changed since the last run: run the pipeline again.": "Splat on muuttunut viimeisimmän ajon jälkeen: aja putki uudelleen.",
    "{name}: the preview cache does not match the file": "{name}: esikatselun välimuisti ei vastaa tiedostoa",
}


def tr(lang: str, text: str, **values) -> str:
    """text in the language lang, with the {values} put in."""
    s = FI.get(text, text) if lang == "fi" else text
    return s.format(**values) if values else s


def number(lang: str, n: int) -> str:
    """29 686 483 (Finnish) or 29,686,483."""
    return f"{n:,}".replace(",", " ") if lang == "fi" else f"{n:,}"


def decimal(lang: str, x: float, digits: int = 2) -> str:
    """2,02 (Finnish) or 2.02."""
    s = f"{x:.{digits}f}"
    return s.replace(".", ",") if lang == "fi" else s
