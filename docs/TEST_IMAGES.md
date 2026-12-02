# テスト画像一覧（手順1）

合計 10 枚。`syn_*` は `scripts/make_synthetic_images.py` で生成し、git に入れている。
写真とイラストはユーザー提供なので git には入れず、ここに SHA-256 を記録して同一性を確認できるようにする。

| ファイル | カテゴリ | 由来 | サイズ | 見どころ |
|---|---|---|---|---|
| syn_icon_flat.png | アイコン | 合成 | 512×512 RGBA | 透明背景（白合成の確認） |
| syn_shapes_basic.png | 単純な図形 | 合成 | 1024×640 | 横長、半透明の重なり |
| syn_flowchart.png | 図（フロー） | 合成 | 1000×1100 | 箱・ひし形・矢印・英語ラベル |
| syn_chart_bar_line.png | 図（グラフ） | 合成 | 1280×800 | 2軸、凡例、小さな数値 |
| syn_cad_lineart.png | 線画（CAD 風） | 合成 | 1400×1000 | 細線、破線、寸法矢印 |
| syn_text_diagram.png | 文字を含む図 | 合成 | 1280×900 | 日本語と英語の混在 |
| photo_sunset_sea.jpg | 写真（風景） | ユーザー提供 | 1512×1080 | 雲のグラデーション、波、マストの細部 |
| photo_gulls_ship.jpg | 写真（物体） | ユーザー提供 | 1512×1080 | カモメ、手すり、ひらがなの書かれた浮き輪 |
| illust_snow_umbrella.png | イラスト | ユーザー提供（ComfyUI で生成） | 1024×1024 | 雪の街並み、透明の傘、細かい髪 |
| illust_knitting_room.png | イラスト | ユーザー提供（ComfyUI で生成） | 1024×1024 | 室内、窓の外の雪、編み物 |

イラストは取り込むときに PNG のメタデータ（ComfyUI のワークフロー）を取り除いた。画素は元ファイルと同一であることを確認済み。

## SHA-256

```
1677bc4ac28a7018dbade860120453e236318f203fc5f55c57cdb5512991e018  illust_knitting_room.png
52de299d0e45b18bec32d65c40901236540b79b1bdfab1dfc6da4b148944b281  illust_snow_umbrella.png
c6c74756776518c72fe231158d47735d1ddf3e74f5972738d307de5773568b48  syn_cad_lineart.png
9a46578430d4ae265a31d823d5ef2d89a6e4c4302cdd126885baab18135ae242  syn_chart_bar_line.png
863eda205c66f3624452e18c4d536bfa5dfec374d9d57b11995b71cf9bd748d5  syn_flowchart.png
b784631df6b6a5223fbf894544f083895e0a09d73bae1d61d0bb98274b314d0e  syn_icon_flat.png
de245d7e1d3234201e8338b3f1368d52b74e2af407b4dd087ab800f021ad2513  syn_shapes_basic.png
3ccaf0cd985dbd5eab9bb699f4b1e06d890ef6783fe82598618ad5b4e984743e  syn_text_diagram.png
b46fcc62bacc824fae029876621ab8cc47a435d33170a920406885fe4beab2d5  photo_gulls_ship.jpg
4699e4d2190deafa94a9a8fa73f654a4826cd4a68b2eca20450e6664c5c36df9  photo_sunset_sea.jpg
```
