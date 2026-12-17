/**
 * The dashboard talks to the Python backend through same-origin rewrites, so
 * the browser never needs CORS and the backend URL is configured in one place.
 * Override with BACKEND_URL (e.g. BACKEND_URL=http://192.168.1.10:8000).
 */
const BACKEND_URL = process.env.BACKEND_URL || "http://127.0.0.1:8000";

/** @type {import('next').NextConfig} */
const nextConfig = {
  reactStrictMode: true,
  async rewrites() {
    return [
      { source: "/api/:path*", destination: `${BACKEND_URL}/api/:path*` },
      { source: "/figures/:path*", destination: `${BACKEND_URL}/figures/:path*` },
    ];
  },
};

export default nextConfig;
