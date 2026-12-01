# Demo image sources

All three inputs are public-domain icons from the **Tango Desktop Project** ("The people from the Tango! project"), downloaded from Wikimedia Commons on 2026-12-02 as the 1280 px PNG renders Commons generates from the original SVG files.

| Input in this folder | Commons file | License |
|---|---|---|
| `tango_applications_graphics.png` | [File:Applications-graphics.svg](https://commons.wikimedia.org/wiki/File:Applications-graphics.svg) | Public domain |
| `tango_face_smile.png` | [File:Face-smile.svg](https://commons.wikimedia.org/wiki/File:Face-smile.svg) | Public domain |
| `tango_weather_few_clouds.png` | [File:Weather-few-clouds.svg](https://commons.wikimedia.org/wiki/File:Weather-few-clouds.svg) | Public domain |

Note: the originals are hand-made SVGs. These demos rasterize them to PNG and ask Unlimited-SVG to recover vectors from the pixels; they are not traced from photos or scans.

The `.svg` files next to them are the unedited output of `usvg_studio` (model `baidu/Unlimited-SVG`, temperature 0, default post-processing, transparency restored from the PNG alpha channel). The comparison figures are made with `scripts/make_demo_figure.py`.
