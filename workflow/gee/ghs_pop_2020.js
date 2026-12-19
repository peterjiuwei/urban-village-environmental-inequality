// UV / RQ population extraction (corrected version)
// GHS-POP R2023A (2020, 100 m)
// Area-weighted extraction and 2020 census calibration
// Negative and masked population values are handled before extraction.
// The published analysis used 1.0311412822. The factor below is computed
// by the supplied script; it has not been independently revalidated.

// 1. Load UV and RQ
var UV_ASSET = 'REPLACE_WITH_UV_ASSET_ID';
var RQ_ASSET = 'REPLACE_WITH_RQ_ASSET_ID';
var uv = ee.FeatureCollection(UV_ASSET);
var nuv = ee.FeatureCollection(RQ_ASSET);

// 2. Load GHS-POP R2023A (2020)
var popOriginal = ee.Image(
  'JRC/GHSL/P2023A/GHS_POP/2020'
).select('population_count');

// Set negative values, including -200 NoData, to zero.
// Fill masked pixels with zero.
var pop = popOriginal
  .where(popOriginal.lt(0), 0)
  .unmask(0)
  .rename('population_count');

// Retain the original 100 m projection.
var popProj = popOriginal.projection();
print('GHS-POP projection:', popProj);

// 3. 2020 census population
// true includes Hong Kong, Macao and Taiwan; false uses mainland China.
var INCLUDE_HMT = true;
var censusPop = INCLUDE_HMT
  ? 1443497378
  : 1411778724;

// 4. National calibration regions
var admin1 = ee.FeatureCollection(
  'WM/geoLab/geoBoundaries/600/ADM1'
);
var regionCodes = INCLUDE_HMT
  ? ['CHN', 'HKG', 'MAC', 'TWN']
  : ['CHN'];
var chinaRegions = admin1.filter(
  ee.Filter.inList('shapeGroup', regionCodes)
);
print('Calibration regions:', chinaRegions.aggregate_histogram('shapeGroup'));
print('Number of calibration regions:', chinaRegions.size());

// 5. Calculate the national correction factor from the repaired raster.
var regionalPop = pop.reduceRegions({
  collection: chinaRegions,
  reducer: ee.Reducer.sum().setOutputs(['pop_raw']),
  crs: popProj,
  scale: 100,
  tileScale: 16
});
var nationalRaw = ee.Number(
  regionalPop.aggregate_sum('pop_raw')
);
var factor = ee.Number(censusPop)
  .divide(nationalRaw);
print('GHS-POP national total:', nationalRaw);
print('2020 census total:', censusPop);
print('NEW correction factor:', factor);

// 6. Inspect RQ FID 67993
var testRQ = nuv.filter(
  ee.Filter.or(
    ee.Filter.eq('FID', 67993),
    ee.Filter.eq('FID', '67993')
  )
);
print('FID=67993 matched features:', testRQ.size());

// Inspect the original raster minimum.
var originalTest = popOriginal.reduceRegions({
  collection: testRQ,
  reducer: ee.Reducer.min().setOutputs(['original_min']),
  crs: popProj,
  scale: 100,
  tileScale: 4
});
print('FID=67993 original minimum:', originalTest);

// Inspect population after repairing invalid values.
var fixedTest = pop.reduceRegions({
  collection: testRQ,
  reducer: ee.Reducer.sum().setOutputs(['pop_raw']),
  crs: popProj,
  scale: 100,
  tileScale: 4
});
print('FID=67993 fixed population:', fixedTest);

// 7. Extract and proportionally correct population per unit.
function extractPopulation(fc) {
  // Area-weighted sum over each polygon.
  var result = pop.reduceRegions({
    collection: fc,
    reducer: ee.Reducer.sum().setOutputs(['pop_raw']),
    crs: popProj,
    scale: 100,
    tileScale: 8
  });
  // Apply the national correction factor.
  return result.map(function(f) {
    var raw = ee.Number(
      ee.Algorithms.If(
        f.get('pop_raw'),
        f.get('pop_raw'),
        0
      )
    );
    var corrected = raw.multiply(factor);
    return f.set({
      'pop_raw': raw,
      'pop_sum': corrected
    });
  });
}

// 8. Calculate UV and RQ population separately.
var uvPop = extractPopulation(uv);
var nuvPop = extractPopulation(nuv);

// 9. Export the final population CSV files.
Export.table.toDrive({
  collection: uvPop,
  description: 'UV_GHSPOP_2020_Final',
  fileFormat: 'CSV',
  selectors: [
    'FID',
    'pop_raw',
    'pop_sum'
  ]
});
Export.table.toDrive({
  collection: nuvPop,
  description: 'RQ_GHSPOP_2020_Final',
  fileFormat: 'CSV',
  selectors: [
    'FID',
    'pop_raw',
    'pop_sum'
  ]
});

// 10. Inspect counts and samples.
print('UV count:', uv.size());
print('RQ count:', nuv.size());
print('UV sample:', uvPop.limit(5));
print('RQ sample:', nuvPop.limit(5));
