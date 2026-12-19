from pathlib import Path as _ReleasePath
import os as _release_os
_CODE_ROOT = _ReleasePath(__file__).resolve().parents[2]
_STUDY_ROOT = _ReleasePath(_release_os.environ['STUDY_ROOT']).resolve()
_EXTERNAL_ROOT = _ReleasePath(_release_os.environ.get('STUDY_EXTERNAL_ROOT', str(_STUDY_ROOT / 'external'))).resolve()
from pathlib import Path
import os,tempfile
import numpy as np,pandas as pd,pyogrio,shapely
from pyproj import Geod,Transformer
D=(_STUDY_ROOT / 'Outputs/正式住区边界面积质量审计')
O=D.parent
M=O/"2020白天LST_全夏季正式分析/2020新版正式分析总表.csv"
S=O/"UV_NUV_GEE_2D_省市修正_20261125"
T=[1,10,100,500,1000]
def geom():
    d=pd.read_csv(M,low_memory=False)
    assert len(d)==232268 and d.unit_uid.is_unique
    blocks=[]
    for typ in ['RQ','UV']:
        f=pyogrio.read_dataframe(S/(typ+'.shp'),columns=['FID'])
        assert f.crs.to_epsg()==4326 and f.FID.is_unique
        f=f[f.FID.isin(d.loc[d.type.eq(typ),'FID'])].copy()
        g=f.geometry.array
        assert shapely.is_valid(g).all() and (~shapely.is_empty(g)).all()
        
        proj=f.to_crs(6933)
        f['area']=proj.area
        geod=Geod(a=6371007.181,f=0)
        f['sphere']=[abs(geod.geometry_area_perimeter(x)[0]) for x in g]
        f['perimeter']=proj.length
        f['vertices']=shapely.get_num_coordinates(g)
        f['type']=typ
        blocks.append(f.drop(columns='geometry'))
    return d.merge(pd.concat(blocks),on=['type','FID'],validate='one_to_one')
cache=Path(tempfile.gettempdir())/'uv_area_quality_232268_dec7.pkl'
if __name__=='__main__':
    geom().to_pickle(cache)
