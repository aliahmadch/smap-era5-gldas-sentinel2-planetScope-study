// AquaFuse spatial support map for the Cavendish 2025 treatment plots.
// Input polygons: private Earth Engine asset uploaded from Cav2025.shp,
// reprojected from UTM Zone 20N to WGS84. Only id and layer attributes
// were retained; original shapefile is unchanged.
// Grid transforms below come from a 2025-07-01 source image for each
// of the exact Earth Engine collections used by AquaFuse.

var plots = ee.FeatureCollection(
  'projects/YOUR-EE-PROJECT/assets/AquaFuse_Cav2025_Treatment_Plots_WGS84');

var specs = {
  ERA5_Land: {
    x0: -360.05, y0: 90.05, dx: 0.1, dy: -0.1,
    column: 2963, row: 436, color: 'ff8c24'
  },
  SMAP_L4_Earth_Engine: {
    x0: -180.0, y0: 85.0445018795655,
    dx: 0.09516256938937351, dy: -0.09516149300142858,
    column: 1222, row: 405, color: '2486db'
  },
  GLDAS_Noah: {
    x0: -180.0, y0: 90.0, dx: 0.25, dy: -0.25,
    column: 465, row: 174, color: '4cb568'
  }
};

function gridCell(spec, column, row, product) {
  var west = spec.x0 + column * spec.dx;
  var east = west + spec.dx;
  var north = spec.y0 + row * spec.dy;
  var south = north + spec.dy;
  var rectangle = ee.Geometry.Rectangle(
    [west, south, east, north], 'EPSG:4326', false);
  var midLat = (south + north) / 2;
  var midLon = (west + east) / 2;
  return ee.Feature(rectangle, {
    product: product, grid_column: column, grid_row: row,
    selected: column === spec.column && row === spec.row,
    area_km2: rectangle.area(1).divide(1e6),
    east_west_km: ee.Geometry.LineString(
      [[west, midLat], [east, midLat]], 'EPSG:4326', false).length(1).divide(1000),
    north_south_km: ee.Geometry.LineString(
      [[midLon, south], [midLon, north]], 'EPSG:4326', false).length(1).divide(1000)
  });
}

function surroundingGrid(spec, product) {
  var cells = [];
  for (var dc = -1; dc <= 1; dc++) {
    for (var dr = -1; dr <= 1; dr++) {
      cells.push(gridCell(spec, spec.column + dc, spec.row + dr, product));
    }
  }
  return ee.FeatureCollection(cells);
}

var selected = [];
Object.keys(specs).forEach(function(product) {
  var spec = specs[product];
  var grid = surroundingGrid(spec, product);
  var cell = gridCell(spec, spec.column, spec.row, product);
  selected.push(cell);
  Map.addLayer(grid.style({color: spec.color, fillColor: '00000000', width: 1}),
               {}, product + ' 3 x 3 grid', false);
  Map.addLayer(ee.FeatureCollection([cell]).style({
    color: spec.color, fillColor: '00000000', width: 4
  }), {}, product + ' shared cell', true);
});

// SMAP's native 9 km EASE-Grid 2.0 differs from the Earth Engine WGS84
// grid used for the matched daily extraction. This map shows the latter.

// The major polygons have IDs 1, 2, 3; other IDs are internal plots.
var site = plots.filter(ee.Filter.inList('id', [1, 2, 3])).geometry().centroid(1);
Map.addLayer(ee.FeatureCollection([ee.Feature(site)]).style({
  color: 'ffffff', fillColor: 'ffeb3b', pointSize: 14, width: 2
}), {}, 'Trial site (zoom in)');
Map.addLayer(plots.filter(ee.Filter.eq('id', 1)).style({
  color: 'ffda45', fillColor: 'ffda4544', width: 3
}), {}, 'AquaSpy major plot');
Map.addLayer(plots.filter(ee.Filter.eq('id', 2)).style({
  color: '42b8ff', fillColor: '42b8ff44', width: 3
}), {}, 'Water Scheduling major plot');
Map.addLayer(plots.filter(ee.Filter.eq('id', 3)).style({
  color: 'f06464', fillColor: 'f0646444', width: 3
}), {}, 'Dryland major plot');
Map.addLayer(plots.filter(ee.Filter.gte('id', 10)).style({
  color: 'ffffff', fillColor: '00000000', width: 2
}), {}, 'Internal treatment plots');

var sensors = ee.FeatureCollection([
  ee.Feature(ee.Geometry.Point([-63.679040, 46.417009]), {name: 'Dryland'}),
  ee.Feature(ee.Geometry.Point([-63.678586, 46.417026]), {name: 'AquaSpy'}),
  ee.Feature(ee.Geometry.Point([-63.678411, 46.416548]), {name: 'Water Scheduling'})
]);
Map.addLayer(sensors.style({color: 'ffffff', pointSize: 8, pointShape: 'circle',
                            width: 2, fillColor: '191919'}), {}, 'Confirmed sensors');

var measured = ee.FeatureCollection(selected);
print('Selected grid cell areas and dimensions', measured);
print('Uploaded plot features (3 major + 10 internal)', plots.size());
print('Use original UTM shapefile for exact small-plot areas: upload max error can shift vertices.');

Map.setOptions('HYBRID');
Map.setCenter(-63.66, 46.415, 10);
