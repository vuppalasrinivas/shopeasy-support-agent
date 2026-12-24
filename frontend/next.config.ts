import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  output: "standalone", // a small self-contained server for the Docker image
  poweredByHeader: false,
  turbopack: { root: __dirname }, // this folder, not a lockfile found higher up
};

export default nextConfig;
