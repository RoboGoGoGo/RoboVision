import { getGaussian, postGaussian } from "../../../src/server/gaussian";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";
export const GET = getGaussian;
export const POST = postGaussian;
