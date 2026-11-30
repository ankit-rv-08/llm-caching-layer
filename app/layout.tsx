import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "SF Cost-Aware LLM Router",
  description: "Enterprise Dual-Cache Engine for LLM routing and token protection",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en" className="h-full antialiased">
      <body className="min-h-full flex flex-col font-sans bg-[#0B0F19] text-slate-200">
        {children}
      </body>
    </html>
  );
}
