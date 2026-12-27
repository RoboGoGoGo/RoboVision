import type { Metadata } from "next";
import type { ReactNode } from "react";
import "@fontsource/dm-sans/latin-400.css";
import "@fontsource/dm-sans/latin-500.css";
import "@fontsource/dm-sans/latin-600.css";
import "@fontsource/dm-sans/latin-700.css";
import "@fontsource/dm-sans/latin-800.css";
import "@fontsource/ibm-plex-mono/latin-400.css";
import "./globals.css";
import "./library.css";
import "./inspector.css";
import "./monitor.css";
import "./recordings.css";
import "./controls.css";
import "./matches.css";
import "./camera.css";
import "./splats.css";
import "./survey.css";

export const metadata: Metadata = {
  title: "RoboVision Studio",
  icons: { icon: "/vision.svg" },
  description:
    "Compare source images with 3D assets and review their robot training episodes.",
  robots: { index: false, follow: false },
};
export default function Layout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
