# 3dgs segmentation

Valmiin 3D Gaussian Splatting -mallin (.ply tai .sog) luokittelu: jokainen gaussi saa luokan,
esimerkiksi kasvillisuus, ajoneuvo, taivas, maa tai rakennus. Luokat voi sen jälkeen viedä
omiksi tiedostoikseen tai piilottaa katselimessa. Työkalu on tehty Helsingin kaupungin
kokeiluun "3DGS-aineistojen segmentointikokeilu 2026".

- Kaikki ajetaan omalla koneella yhdellä NVIDIA-näytönohjaimella.
- SAM 3 tunnistaa kohteet kuvista tekstihakusanoilla, ja tulos siirretään kuvista gausseille.
- Käyttö onnistuu selaimessa toimivalla käyttöliittymällä tai komentoriviltä.

In English: [README.md](README.md) (komentorivin tarkempi kuvaus) ja
[app/README.md](app/README.md) (käyttöliittymän tarkempi kuvaus).

## Segmentaation toiminta

1. Splatista tarvitaan 2D-näkymiä. Ne ovat joko alkuperäiset valokuvat kamerapaikkoineen tai
   pelkästä splatista renderöidyt virtuaalikameroiden näkymät.
2. SAM 3 etsii jokaisesta näkymästä luokkien hakusanat (esimerkiksi "tree", "car") ja tekee
   niistä maskit.
3. Maskit siirretään gausseille: jokainen gaussi saa ääniä sen mukaan, kuinka paljon se näkyy
   kunkin luokan maskeissa. Äänet tasoitetaan lähinaapureiden kesken, ja eniten ääniä saanut
   luokka voittaa. Jos mikään luokka ei voita selvästi, gaussi jää luokkaan "unknown".

## Asennus (Windows, NVIDIA)

### 1. Lataa tämä repositorio

Avaa repositorion sivu GitHubissa, paina vihreää **Code**-painiketta ja valitse
**Download ZIP**. Pura ZIP-tiedosto haluamaasi kansioon, esimerkiksi `D:\3DGS-Segmentation`
(hiiren oikea painike ZIP-tiedoston päällä → *Pura kaikki* / *Extract All*). `install.bat`ia ei
voi ajaa suoraan ZIPin sisältä.

### 2. Aja `install.bat`

Kaksoisklikkaa repositorion kansiossa tiedostoa **`install.bat`**.

Ikkunassa näkyy vaihe kerrallaan (`[1/7]` … `[7/7]`), mitä `install.bat` tekee:

1. tarkistaa, että NVIDIA-näytönohjain ja [tarvittavat ohjelmat](#tarvittavat-ohjelmat) löytyvät.
   Jos Python 3.12, Visual Studio 2022 Build Tools, CUDA 12.8 tai Node.js puuttuu, se kysyy:
   **1** = asenna nyt tai **2** = asennan itse (näyttää latauslinkin). Asennettavaksi ladattu
   tiedosto tarkistetaan (tarkistussumma tai valmistajan allekirjoitus) ennen kuin se ajetaan:
   - Python 3.12.10 asennetaan tälle Windows-käyttäjälle ilman järjestelmänvalvojan oikeuksia.
   - Visual Studio 2022 Build Tools (*Desktop development with C++* suositeltuine osineen) ja
     CUDA 12.8 (vain gsplatin käännökseen tarvittavat osat, ei näytönohjaimen ajuria)
     asennetaan koko koneelle C:-asemalle. Windows kysyy järjestelmänvalvojan oikeuksia; jos
     niitä ei ole, asenna ohjelma itse tai pyydä IT-tukea. CUDA-asennus asettaa
     Windowsin muuttujan `CUDA_PATH` osoittamaan versioon 12.8; muut CUDA-versiot jäävät koneelle.
   - Jos Windows pitää käynnistää uudelleen Visual Studion asennuksen jälkeen, `install.bat`
     kertoo sen: käynnistä uudelleen ja aja `install.bat` uudelleen.
   - Node.js ladataan tämän kansion sisään (`tools\node`); Windowsiin ei asenneta mitään.
2. tekee kansioon oman Python-ympäristön (`.venv`),
3. asentaa siihen PyTorchin ja muut kirjastot, aina samat versiot,
4. lataa SAM 3:n koodin Metan GitHubista (testattu versio),
5. kääntää gsplatin tämän koneen näytönohjaimelle (kerran, noin 1,5 minuuttia),
6. asentaa 3D-katselimen muunnostyökalun (Node.js) ja
7. tarkistaa lopuksi, että kaikki latautuu, ja kertoo, löytyikö `sam3.pt`.

NVIDIA-ajuria `install.bat` ei asenna, eikä se lataa mallitiedostoa `sam3.pt`, koska lataus
vaatii hyväksytyn Hugging Face -tunnuksen. Jos jotain jää puuttumaan, `install.bat` kertoo
lopuksi kohdassa *Still to do*, mitä vielä pitää tehdä.

Ensimmäinen asennus kestää 5–15 minuuttia verkkoyhteyden nopeudesta riippuen (PyTorch on
noin 3 Gt:n lataus). Jos asennus pysähtyy, ikkunassa lukee syy. Korjaa se ja aja
`install.bat` uudelleen: jo tehdyt vaiheet ohitetaan.

Kansion ulkopuolelle asennus kirjoittaa edellä mainittujen ohjelmien lisäksi vain
piilotettuun kansioon `%LOCALAPPDATA%` (`C:\Users\<käyttäjä>\AppData\Local`):

| Kansio | Sisältö | Koko | Saa poistaa |
|---|---|---|---|
| `pip\cache` | Pythonin latausvälimuisti | ~3 Gt | kyllä |
| `npm-cache` | Node.js:n latausvälimuisti | muutama Mt | kyllä |
| `torch_extensions\…\gsplat_cuda` | käännetty gsplat | ~50 Mt | ei |

Käännetty gsplat luetaan joka ajossa; jos se poistetaan, aja `install.bat` uudelleen.

### 3. Lataa SAM 3 -mallitiedosto

1. Avaa https://huggingface.co/facebook/sam3, kirjaudu Hugging Faceen ja pyydä pääsyä
   lomakkeella. Meta hyväksyy pyynnöt käsin, joten hyväksyntä voi kestää.
2. Kun pääsy on hyväksytty, avaa välilehti **Files and versions** ja lataa tiedosto
   **`sam3.pt`** (3,45 Gt). Muita tiedostoja (esimerkiksi `model.safetensors`) ei tarvita.
3. Kopioi tiedosto repositorion kansioon `models\` (polku `models\sam3.pt`). Tiedoston voi myös
   pitää muualla ja valita sen käyttöliittymän asetuksista (*Settings*).

SAM 3:n koodilla ja mallitiedostolla on Metan oma lisenssi (SAM License), katso
[Lisenssit](#lisenssit).

### 4. Käynnistä

Kaksoisklikkaa **`app\start.bat`**. Käyttöliittymä aukeaa selaimeen.

Jokaisella puretulla kopiolla on oma asennuksensa. Kun päivität uuteen versioon, pura uusi ZIP
vanhan kansion päälle (korvaa tiedostot), niin asennus, projektit ja `models\sam3.pt` säilyvät.
Jos purat sen uuteen kansioon, aja siinä ensin `install.bat`.

### Tarvittavat ohjelmat

| Ohjelma | Lataus | Huomioitavaa |
|---|---|---|
| NVIDIA-näytönohjaimen ajuri | https://www.nvidia.com/drivers | Uusin ajuri. Testattu RTX 4090:llä (24 Gt). |
| Python 3.12.10 | https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe | Valinnainen: jos Python 3.12 puuttuu, `install.bat` kysyy, asennetaanko se automaattisesti. Käsin asennettaessa oletusvalinnat käyvät. 3.12.10 on viimeinen 3.12, jolle on Windows-asennusohjelma; Python install manageria ei tarvita, ja uudempi Python saa olla koneella rinnalla. |
| Visual Studio 2022 Build Tools | https://aka.ms/vs/17/release/vs_BuildTools.exe | Valinnainen: `install.bat` voi asentaa sen. Käsin asennettaessa valitse *Desktop development with C++*. Visual Studio 2026 ei käy CUDA 12.8:n kanssa; jos koneella on jo Visual Studio 2022 C++-työkaluineen, se käy. |
| CUDA Toolkit 12.8 | https://developer.nvidia.com/cuda-12-8-1-download-archive | Valinnainen: `install.bat` voi asentaa sen. Juuri 12.8: versio 13 ei käy. Muut CUDA-versiot saavat olla koneella rinnalla. |
| Node.js (LTS) | https://nodejs.org/ | Valinnainen: jos Node.js puuttuu, `install.bat` voi ladata sen tämän kansion sisään (`tools\node`), jolloin Windowsiin ei asenneta mitään. Tarvitaan 3D-katselimen tiedostoihin. |

## Asennus komentoriviltä (PowerShell)

Tämä korvaa vaiheen 2. [Tarvittavat ohjelmat](#tarvittavat-ohjelmat) asennetaan silloin itse,
ja lisäksi tarvitaan Git. Aja repositorion kansiossa samat vaiheet kuin `install.bat`:ssa:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python -m pip install numpy==1.26.4 scipy==1.15.3 opencv-python==4.11.0.86 pillow pycolmap pyyaml tqdm ninja
$env:BUILD_NO_CUDA=1; .\.venv\Scripts\python -m pip install gsplat==1.5.3; Remove-Item Env:BUILD_NO_CUDA
git clone https://github.com/facebookresearch/sam3 third_party/sam3
git -C third_party/sam3 checkout 5f8e0647a147089f350f6b0feb03985f31cac94f
.\.venv\Scripts\python -m pip install -e third_party/sam3 einops psutil pycocotools hydra-core omegaconf "triton-windows>=3.8,<3.9"
.\.venv\Scripts\python scripts\patch_gsplat_windows.py           # kolme pientä Windows-korjausta
scripts\vsenv.bat .venv\Scripts\python scripts\build_gsplat.py   # kääntää gsplatin kerran
npm install --prefix tools/splat-transform                       # katselimen SOG-tiedostot
```

`scripts\vsenv.bat` etsii CUDA 12.8:n, Visual Studio 2022:n ja näytönohjaimen arkkitehtuurin
itse. Muualle asennetun CUDA 12.8:n polun voi antaa muuttujalla `SEG_CUDA_HOME`.

## Pikaopas: käyttöliittymä

Käynnistä `app\start.bat`. Selain avautuu osoitteeseen http://127.0.0.1:8780/. Sivu toimii
vain tällä koneella. Ohjeen kuvat ja painikkeiden nimet ovat käyttöliittymän englanninkielisestä
versiosta. Ratas-painikkeesta (*Settings*) avautuvissa asetuksissa annetaan SAM 3
-mallitiedoston polku.

Työ etenee kolmessa välilehdessä: **Setup**, **Process** ja **Results**. Kuvaa klikkaamalla
sen saa täyteen kokoon.

<table>
<tr>
<td width="42%" valign="top">

### 1. Luo projekti ja valitse luokat

1. Paina **New project** ja lisää splat (*Add files…*), tai pudota .ply- tai .sog-tiedostot
   suoraan vasemman reunan listaan.
2. **Camera path** ja **Original images** ovat valinnaisia. Ne määräävät, mitä SAM 3 katsoo
   (taulukko kuvien alla).
3. Valitse kohdassa **Segmentations** luokkien esiasetus (*Preset*, esimerkiksi *Aerial*) tai
   muokkaa taulukkoa: väri, luokan nimi ja hakusanat. **Hakusanat kirjoitetaan englanniksi**,
   koska SAM 3 ei tunnista suomenkielisiä sanoja. *Count* laskee luokan erilliset kohteet,
   esimerkiksi autot.

Tulokset tallentuvat splatin viereen kansioon `<splatin nimi>_segmentation`.

</td>
<td width="58%" valign="top">
<a href="docs/img/01_setup.png"><img src="docs/img/01_setup.png" alt="Setup: splatin lisäys ja luokat" width="100%"></a>
</td>
</tr>
<tr>
<td width="42%" valign="top">

### 2. Sijoita kamerat

Kun tuotuna on vain splat-tiedosto, virtuaalikamerat sijoitetaan automaattisesti
(**Camera placements**).

- Valitse esiasetus: **Aerial** (kamerat ruudukossa kohteen yllä) tai **Street level**
  (kamerat silmän korkeudella vapaalla maalla).
- Säädä tarvittaessa korkeutta, sijaintien välistä etäisyyttä, sijaintien enimmäismäärää ja
  kallistusta. Lukua voi muuttaa vetämällä sitä sivusuunnassa.
- **3D preview** näyttää splatin pisteinä ja kamerat kahdesta suunnasta. Yksittäisen kameran
  voi siirtää vetämällä tai poistaa (*Delete camera*). *Reset cameras* kumoaa muutokset.

</td>
<td width="58%" valign="top">
<a href="docs/img/02_cameras.jpg"><img src="docs/img/02_cameras.jpg" alt="Camera placements ja 3D preview" width="100%"></a>
</td>
</tr>
<tr>
<td width="42%" valign="top">

### 3. Kokeile tunnistusta ennen ajoa

1. Paina esikatselun vasemman näkymän kamerapainiketta. Näkymä vaihtuu valitun kameran
   kuvaksi. Nuolilla siirrytään näkymästä ja sijainnista toiseen.
2. Paina **Detect**. SAM 3 ajetaan tälle yhdelle näkymälle, ja luokkien värit piirtyvät kuvan
   päälle.
3. Jos jokin jää tunnistamatta, kokeile muita hakusanoja tai pienennä arvoa **SAM 3 detection
   threshold**. Silloin SAM 3 tunnistaa enemmän, mutta tekee myös vääriä tunnistuksia.
4. **SAM 3 mask expansion** laajentaa maskeja annetun määrän pikseleitä, jos niistä jää pois
   kohteiden reunoja tai ohuita osia. Muutos ajaa uudelleen vain siirron gausseille, ei SAM 3:a.

Kun näkymät näyttävät hyviltä, paina **Next: Process**.

</td>
<td width="58%" valign="top">
<a href="docs/img/03_detect.jpg"><img src="docs/img/03_detect.jpg" alt="Koetunnistus yhdestä kameranäkymästä" width="100%"></a>
</td>
</tr>
<tr>
<td width="42%" valign="top">

### 4. Aja

1. Valitse kohdassa **Export**, mitä tiedostoja ajon jälkeen kirjoitetaan:
   - *Separate .ply*: yksi tiedosto jokaisesta valitusta luokasta.
   - *One .ply with id*: valitut luokat yhdessä tiedostossa, jossa jokaisella gaussilla on
     kentät `class_id` ja `class_conf`.
2. Paina **Start**. Vaiheet ajetaan peräkkäin, ja jokaisesta näkyy eteneminen ja jäljellä
   oleva aika. Ajon aikana Windows ei mene lepotilaan itsestään (näyttö voi sammua); kannen
   sulkeminen tai *Sleep*-valinta kuitenkin keskeyttää ajon. **Stop** keskeyttää käynnissä olevan vaiheen. Loki (*Log*) näkyy sivun
   alaosassa.

Useita splatteja voi ajaa jonona: jokaisesta tehdään oma projekti, ja vasemman reunan
**Run queue** ajaa kaikki ajamattomat peräkkäin.

</td>
<td width="58%" valign="top">
<a href="docs/img/04_process.png"><img src="docs/img/04_process.png" alt="Process: vientiasetukset ja vaiheet" width="100%"></a>
</td>
</tr>
<tr>
<td width="42%" valign="top">

### 5. Katso tulokset

**Results**-välilehdellä näkyvät luokkien gaussimäärät ja osuudet, lasketut kohteet
(*Objects counted*) sekä viedyt tiedostot (*Exported files*).

**Open 3D viewer** avaa tuloksen selaimeen.

</td>
<td width="58%" valign="top">
<a href="docs/img/05_results.png"><img src="docs/img/05_results.png" alt="Results: luokkien osuudet, lasketut kohteet ja viedyt tiedostot" width="100%"></a>
</td>
</tr>
<tr>
<td width="42%" valign="top">

### 6. 3D-katselin

Katselimessa luokat saa päälle ja pois valintaruuduista.

- *Colour by class* näyttää luokkien värit oikeiden värien sijaan.
- *Hide vegetation + vehicle* näyttää kohteen ilman puita ja autoja.
- *Show boxes* ja nuolet lasketun luokan vieressä näyttävät lasketut kohteet yksi kerrallaan.

</td>
<td width="58%" valign="top">
<a href="docs/img/06_viewer.jpg"><img src="docs/img/06_viewer.jpg" alt="3D-katselin, luokat väritettynä" width="100%"></a>
</td>
</tr>
</table>

### Mitä SAM 3 katsoo

Se, mitä SAM 3 katsoo, riippuu vaiheessa 1 annetuista tiedoista:

| Annettu | SAM 3 katsoo |
|---|---|
| vain splat | virtuaalikameroiden renderöintejä |
| splat + *Camera path* (COLMAP) | renderöintejä oikeista kamerapaikoista |
| splat + *Camera path* + *Original images* | oikeita valokuvia (noin 10 prosenttiyksikköä tarkempi) |

*Camera path* voi olla COLMAP-malli tai RealityScanin .csv ja harva pistepilvi. RealityScanin
.csv tarvitsee aina myös kuvat.

## Exportit

Exportattujen .ply-tiedostojen kentät:

| Kenttä | Tyyppi | Sisältö |
|---|---|---|
| `class_id` | uchar | luokan numero, 0 = unknown |
| `class_conf` | float | luokittelun varmuus |

Tiedostot kirjoitetaan kansioon `<splatin nimi>_segmentation\export\` tai *Process*-välilehdellä
valittuun kansioon:

- `<splatin nimi>_<luokka>.ply`: yksi luokka
- `<splatin nimi>_labels.ply`: valitut luokat yhdessä tiedostossa
- `<splatin nimi>_export.json`: luettelo kirjoitetuista tiedostoista

## Komentorivi

Käyttöliittymä ajaa samat skriptit, joita voi ajaa myös käsin. Kopioi
`configs/example_street.yaml` (katutaso, COLMAP) tai `configs/example_aerial.yaml`
(ilmakuvaus, RealityScan) ja aseta polut.

```powershell
$py = ".\.venv\Scripts\python"
$cfg = "configs\oma.yaml"
# Reitti A: pelkkä splat, virtuaalikamerat
& $py scripts\virtual_views.py $cfg --name virtual --aerial
& $py scripts\run_lift.py $cfg --source virtual --name t1_virtual
# Reitti A': oikeat kuvat ja COLMAP-kamerat
& $py scripts\masks_real.py $cfg
& $py scripts\run_lift.py $cfg --source real --split all --name t2_all
# Vienti ja katselin
& $py scripts\export_run.py $cfg t2_all --dest D:\exports\kohde --embedded --without vegetation vehicle
& $py scripts\make_viewer.py $cfg t2_all
```

Splatin ja kameroiden on oltava samassa koordinaatistossa. Jos splattia on siirretty,
käännetty tai skaalattu koulutuksen jälkeen, kamerat eivät enää osu kohdalleen.

Kaikki valinnat, omat luokat, RealityScan-tuonti ja arviointiskriptit on kuvattu tiedostossa
[README.md](README.md).

## Lisenssit

Tämän repositorion lisenssi on Apache 2.0 (© 2026 Laskos Virtuals Oy): [LICENSE](LICENSE) ja
[NOTICE](NOTICE). Koodia saa käyttää, muokata ja jakaa vapaasti, myös kaupallisesti.
Koodi toimitetaan sellaisenaan, ilman takuuta tai vastuuta (LICENSE, kohdat 7 ja 8).

| Osa | Lisenssi | Käyttö |
|---|---|---|
| gsplat 1.5.3 | Apache 2.0 | renderöinti ja äänten siirto gausseille |
| SAM 3, koodi ja mallipainot | Meta SAM License (oma lisenssi, jossa on käyttörajoituksia) | |
| PyTorch | BSD-3 | |
| pycolmap | BSD-3 | kameroiden tuonti |
| NumPy, SciPy, OpenCV | BSD / Apache 2.0 | |
| PlayCanvas-moottori, splat-transform | MIT | katselin ja SOG-muunnos (Node.js) |
