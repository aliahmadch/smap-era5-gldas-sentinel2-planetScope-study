// AquaFuse: daily ERA5-Land and SMAP L4 v8 values for the grid cells
// containing all three confirmed 2023-2025 field sensors.
// One product value per UTC day is shared by AquaSpy, Dryland, and
// Water Scheduling. No neighbouring cells are spatially averaged.
// The SMAP point identifies the Earth Engine regridded image cell,
// not the original NSIDC EASE-Grid footprint center.

var era5 = ee.ImageCollection('ECMWF/ERA5_LAND/HOURLY');
var smap = ee.ImageCollection('NASA/SMAP/SPL4SMGP/008');

var era5Cell = ee.Geometry.Point([-63.7, 46.4]);
var smapEeCell = ee.Geometry.Point([-63.66375892149088, 46.45651646748621]);

var seasons = [
  {start: '2023-06-09', days: 105},
  {start: '2024-06-08', days: 105},
  {start: '2025-06-29', days: 107}
];

var dates = [];
seasons.forEach(function(season) {
  for (var i = 0; i < season.days; i++) {
    dates.push(new Date(Date.parse(season.start + 'T00:00:00Z') +
                        i * 86400000).toISOString().slice(0, 10));
  }
});

var daily = ee.FeatureCollection(dates.map(function(day) {
  var start = ee.Date(day);
  var end = start.advance(1, 'day');
  var eraDay = era5.filterDate(start, end);
  var smapDay = smap.filterDate(start, end);

  var eraBands = [
    'volumetric_soil_water_layer_1',  // 0-7 cm
    'volumetric_soil_water_layer_2',  // 7-28 cm
    'volumetric_soil_water_layer_3'   // 28-100 cm
  ];
  var smapBands = ['sm_surface', 'sm_rootzone'];  // 0-5 and 0-100 cm

  // The first source image supplies the original Earth Engine grid.
  // The mean below is across hours within one day, not across grid cells.
  var eraValues = eraDay.select(eraBands).mean().reduceRegion({
    reducer: ee.Reducer.first(),
    geometry: era5Cell,
    crs: ee.Image(eraDay.first()).select(eraBands[0]).projection(),
    scale: 11132,
    maxPixels: 100
  });
  var smapValues = smapDay.select(smapBands).mean().reduceRegion({
    reducer: ee.Reducer.first(),
    geometry: smapEeCell,
    crs: ee.Image(smapDay.first()).select(smapBands[0]).projection(),
    scale: 11000,
    maxPixels: 100
  });

  var e1 = ee.Number(eraValues.get(eraBands[0]));
  var e2 = ee.Number(eraValues.get(eraBands[1]));
  var e3 = ee.Number(eraValues.get(eraBands[2]));
  return ee.Feature(null, {
    date_utc: day,
    era5_grid_center_lat: 46.4,
    era5_grid_center_lon: -63.7,
    smap_ee_grid_center_lat: 46.45651646748621,
    smap_ee_grid_center_lon: -63.66375892149088,
    era5_layer_1_0_7_vwc: e1,
    era5_layer_2_7_28_vwc: e2,
    era5_layer_3_28_100_vwc: e3,
    smap_surface_0_5_vwc: smapValues.get('sm_surface'),
    smap_rootzone_0_100_vwc: smapValues.get('sm_rootzone'),
    era5_profile_target_10_60_vwc: e2.multiply(18).add(e3.multiply(32)).divide(50),
    era5_hourly_image_count: eraDay.size(),
    smap_three_hourly_image_count: smapDay.size()
  });
}));

print('AquaFuse shared-cell daily series', daily);
print('Expected daily rows', dates.length);  // 317

// Optional CSV export: uncomment and run the task in Earth Engine's Tasks tab.
// Export.table.toDrive({
//   collection: daily,
//   description: 'AquaFuse_ERA5_SMAP_Shared_Cell_Daily_2023_2025',
//   fileFormat: 'CSV'
// });
