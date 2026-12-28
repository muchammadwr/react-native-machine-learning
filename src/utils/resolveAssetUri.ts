import { Image, ImageSourcePropType } from "react-native";

export function resolveBundledAssetUri(asset: ImageSourcePropType): string {
  if (typeof asset === "string") {
    return asset;
  }
  if (typeof asset === "object" && asset !== null && "uri" in asset && typeof asset.uri === "string") {
    return asset.uri;
  }
  const resolved = Image.resolveAssetSource(asset);
  return resolved?.uri ?? "";
}
