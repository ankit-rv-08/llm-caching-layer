import { describe, it, expect } from "vitest";
import { cosineSimilarity, defaultNormalizePrompt, estimateTokens } from "../../src/utils/math";

describe("Math and normalization utilities", () => {
  it("calculates exact cosine similarity for identical unit vectors", () => {
    const a = [1, 0, 0];
    const b = [1, 0, 0];
    expect(cosineSimilarity(a, b)).toBeCloseTo(1.0, 5);
  });

  it("calculates 0 cosine similarity for orthogonal vectors", () => {
    const a = [1, 0, 0];
    const b = [0, 1, 0];
    expect(cosineSimilarity(a, b)).toBeCloseTo(0.0, 5);
  });

  it("calculates cosine similarity for arbitrary vectors", () => {
    const a = [3, 4]; // norm = 5
    const b = [4, 3]; // norm = 5, dot = 24
    expect(cosineSimilarity(a, b)).toBeCloseTo(24 / 25, 4); // 0.96
  });

  it("handles zero vectors gracefully without NaN", () => {
    const a = [0, 0, 0];
    const b = [1, 2, 3];
    expect(cosineSimilarity(a, b)).toBe(0);
  });

  it("handles mismatched vector dimensions safely", () => {
    expect(cosineSimilarity([1, 2], [1, 2, 3])).toBe(0);
  });

  it("normalizes prompts consistently", () => {
    expect(defaultNormalizePrompt("  What   is SFCollab?  ")).toBe("what is sfcollab?");
    expect(defaultNormalizePrompt("How to Deploy? \n")).toBe("how to deploy?");
  });

  it("estimates token count reliably", () => {
    expect(estimateTokens("")).toBe(0);
    expect(estimateTokens("hello")).toBe(2);
    expect(estimateTokens("a".repeat(400))).toBe(100);
  });
});
