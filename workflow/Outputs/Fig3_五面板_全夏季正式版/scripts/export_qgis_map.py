from pathlib import Path as _ReleasePath
import os as _release_os
_CODE_ROOT = _ReleasePath(__file__).resolve().parents[3]
_STUDY_ROOT = _ReleasePath(_release_os.environ['STUDY_ROOT']).resolve()
_EXTERNAL_ROOT = _ReleasePath(_release_os.environ.get('STUDY_EXTERNAL_ROOT', str(_STUDY_ROOT / 'external'))).resolve()
from pathlib import Path
import csv,sys,os
from qgis.core import *
from qgis.PyQt.QtCore import QVariant
P=(_STUDY_ROOT / 'Outputs/Fig3_五面板_全夏季正式版')
app=QgsApplication([],False);app.setPrefixPath(os.environ['QGIS_PREFIX_PATH'],True);app.initQgis()
proj=QgsProject.instance();assert proj.read(str(_EXTERNAL_ROOT / 'fig3_2.0/a.qgz'))
layer=proj.mapLayersByName('Fig3_345城代表点')[0]
rows=list(csv.DictReader((P/'data/panel_a_map.csv').open(encoding='utf-8-sig')))
mem=QgsVectorLayer('Point?crs=EPSG:4326','summer','memory');pr=mem.dataProvider()
cols=['city_uid','gb','city_name_std','delta','above3','UV_total','RQ_total']
pr.addAttributes([QgsField(c,QVariant.String if i<3 else QVariant.Double) for i,c in enumerate(cols)]);mem.updateFields()
for r in rows:
    f=QgsFeature(mem.fields());f.setAttributes([r[c] if i<3 else float(r[c]) for i,c in enumerate(cols)])
    if r['longitude']:f.setGeometry(QgsGeometry.fromPointXY(QgsPointXY(float(r['longitude']),float(r['latitude']))))
    assert pr.addFeatures([f])[0]
mem.updateExtents();gp=str(P/'data/panel_a_map.gpkg')
opts=QgsVectorFileWriter.SaveVectorOptions();opts.driverName='GPKG';opts.layerName='cities'
res=QgsVectorFileWriter.writeAsVectorFormatV3(mem,gp,proj.transformContext(),opts);assert res[0]==0,res
renderer=layer.renderer().clone();layer.setDataSource(gp+'|layername=cities','Fig3 full summer','ogr',QgsDataProvider.ProviderOptions());layer.setRenderer(renderer)
assert layer.isValid() and layer.featureCount()==len(rows)
layout=proj.layoutManager().layoutByName('1')
for item in layout.items():
    if isinstance(item,QgsLayoutItemMap):
        assert all(x.isValid() for x in item.layers())
        print(item.id(),[x.name() for x in item.layers()],flush=True)
settings=QgsLayoutExporter.PdfExportSettings();settings.forceVectorOutput=True
assert QgsLayoutExporter(layout).exportToPdf(str(P/'assets/新版QGIS地图.pdf'),settings)==QgsLayoutExporter.Success
