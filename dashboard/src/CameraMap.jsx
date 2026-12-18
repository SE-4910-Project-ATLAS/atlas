import { useEffect, useRef } from 'react';
import * as L from 'leaflet';
import 'leaflet/dist/leaflet.css';
import { STATUS_LABELS, parseTs, statusOf } from './cameras.js';

// Pilot area: Konak, İzmir, around the İZUM cameras (backend/README.md, S4PT-63).
const PILOT_CENTER = [38.41, 27.1075];
const PILOT_ZOOM = 14;

const STATUS_COLORS = {
  online: '#1a7f37',
  offline: '#cf222e',
  unknown: '#6e7781',
};

// OpenStreetMap tiles; ODbL requires this attribution wherever the map data is shown
// (THIRD_PARTY_LICENSES.md).
const TILE_URL = 'https://tile.openstreetmap.org/{z}/{x}/{y}.png';
const ATTRIBUTION =
  '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors';

function popupContent(camera) {
  // Built from DOM nodes, not an HTML string, so a camera name cannot inject markup.
  const root = document.createElement('div');
  const title = document.createElement('strong');
  title.textContent = camera.name;
  const details = document.createElement('div');
  const since = camera.status_ts
    ? ` since ${new Date(parseTs(camera.status_ts)).toLocaleString()}`
    : '';
  details.textContent = `${camera.id} · ${STATUS_LABELS[statusOf(camera)]}${since}`;
  const view = document.createElement('div');
  view.textContent =
    camera.view_bearing == null
      ? 'Viewing direction not known'
      : `Looks toward ${Math.round(camera.view_bearing)}°`;
  root.append(title, details, view);
  return root;
}

const ALERT_COLOR = '#bf3989'; // ring around a camera with a recent alert card (FR-36)

function markerStyle(camera, alerted) {
  return {
    radius: alerted ? 13 : 9,
    color: alerted ? ALERT_COLOR : '#ffffff',
    weight: alerted ? 5 : 2,
    fillColor: STATUS_COLORS[statusOf(camera)],
    fillOpacity: 1,
  };
}

// Implements: FR-35 rev 1, FR-36 rev 1
// Live map of the cameras: one marker per camera, coloured by its status, with a thick ring
// when the camera has a recent emergency-vehicle alert (`alerted`, a Set of camera ids).
// Markers are updated in place, so an open popup stays open when a status changes.
export default function CameraMap({ cameras, alerted }) {
  const containerRef = useRef(null);
  // The Leaflet map, its markers by camera id, and whether the view was fitted to them.
  const leafletRef = useRef({ map: null, markers: new Map(), fitted: false });

  useEffect(() => {
    const leaflet = leafletRef.current;
    const map = L.map(containerRef.current).setView(PILOT_CENTER, PILOT_ZOOM);
    L.tileLayer(TILE_URL, { maxZoom: 19, attribution: ATTRIBUTION }).addTo(map);
    leaflet.map = map;
    return () => {
      map.remove();
      leaflet.map = null;
      leaflet.markers.clear();
      leaflet.fitted = false;
    };
  }, []);

  useEffect(() => {
    const leaflet = leafletRef.current;
    const { map, markers } = leaflet;
    if (!map) return;

    for (const [id, marker] of markers) {
      if (!cameras.has(id)) {
        marker.remove();
        markers.delete(id);
      }
    }
    for (const camera of cameras.values()) {
      let marker = markers.get(camera.id);
      if (!marker) {
        marker = L.circleMarker([camera.lat, camera.lon]).addTo(map);
        markers.set(camera.id, marker);
      }
      marker.setLatLng([camera.lat, camera.lon]);
      const isAlerted = alerted.has(camera.id);
      marker.setStyle(markerStyle(camera, isAlerted));
      if (isAlerted) {
        marker.bringToFront();
      }
      const alertText = isAlerted ? ' · Alert' : '';
      const label = `${camera.name}: ${STATUS_LABELS[statusOf(camera)]}${alertText}`;
      if (marker.getTooltip()) {
        marker.setTooltipContent(label);
      } else {
        marker.bindTooltip(label);
      }
      if (marker.getPopup()) {
        marker.setPopupContent(popupContent(camera));
      } else {
        marker.bindPopup(popupContent(camera));
      }
    }

    // Show all cameras once, when they are first loaded; later the operator's view stays.
    if (!leaflet.fitted && cameras.size > 0) {
      const bounds = L.latLngBounds([...cameras.values()].map((c) => [c.lat, c.lon]));
      map.fitBounds(bounds, { padding: [40, 40], maxZoom: 16 });
      leaflet.fitted = true;
    }
  }, [cameras, alerted]);

  return <div ref={containerRef} className="camera-map" aria-label="Camera map" />;
}
