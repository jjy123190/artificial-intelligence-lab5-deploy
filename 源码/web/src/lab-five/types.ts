export type MethodId = "A" | "B" | "C" | "C_plus";
export type SplitId = "train" | "dev" | "test";
export type Metric = "EM" | "F1";
export interface Method {
  id: MethodId;
  name: string;
  short: string;
  color: string;
  description: string;
}
export interface Split {
  id: SplitId;
  name: string;
  total: number;
  labeled: number;
  groups: number;
  note: string;
}
export interface Summary {
  split: SplitId;
  method: MethodId;
  total: number;
  labeled: number;
  emCount: number;
  emPercent: number;
  f1: number;
  coveragePercent: number;
  answeredAuto: number;
  retrievalHits3: number | null;
  retrievalRecall3: number | null;
  uniqueCalls: number;
  extraCalls: number;
  extraGenerationSeconds: number;
  missingLabels: number;
  retrievalMissEMMiss: number | null;
  retrievedButEMMiss: number | null;
  partialOverlapMiss: number;
  noOverlapMiss: number;
}
export interface Pair {
  split: SplitId;
  method: MethodId;
  reference: MethodId;
  emDeltaPP: number;
  f1Delta: number;
  emCI95: [number, number];
  f1CI95: [number, number];
  emGains: number;
  emLosses: number;
  f1Gains: number;
  f1Losses: number;
  groups: number;
  replicates: number;
  seed: number;
}
export type CurvePoint = {
  position: number;
  key: string;
  labeledSoFar: number;
  progressPercent: number;
} & Record<`${MethodId}_${Metric}`, number | null>;
export interface Answer {
  answer: string;
  answerEn: string | null;
  em: number | null;
  f1: number | null;
  answeredAuto: boolean;
  retrieved: string[];
  cited: string[];
  goldInTop3: boolean | null;
  renderingKind: string | null;
  nameProtection: boolean;
}
export interface Case {
  key: string;
  split: SplitId;
  group: string;
  question: string;
  questionMt: string | null;
  references: string[];
  goldDocId: string;
  goldTitle: string;
  answers: Record<MethodId, Answer>;
  improvedVsC: boolean;
  improvedVsB: boolean;
}
export interface Bundle {
  version: string;
  generatedAt: string;
  model: string;
  seed: number;
  methods: Method[];
  splits: Split[];
  summary: Summary[];
  paired: Pair[];
  curves: Record<SplitId, CurvePoint[]>;
  cases: Case[];
  notes: string[];
  audit: {
    passed: boolean;
    samePopulation: {
      split: SplitId;
      method: MethodId;
      questionCount: number;
      labeledCount: number;
      orderedKeysSha256: string;
      samePopulation: boolean;
    }[];
    historicalReplayed: boolean;
    oldArtifactsUnchanged: boolean;
    newPredictionsSealedAt: string;
    newPredictionsSHA256: string;
    newGenerationRows: number;
    newUniqueCalls: number;
    freezeSHA256: string;
    parameterUpdates: number;
    testSelectedParameters: boolean;
    factEvaluator: null;
  };
  downloads: Record<string, string>;
}
export type Corpus = Record<
  string,
  { title: string; text: string; titleHa: string; textHa: string }
>;
export const num = (v: number, digits = 2) => v.toFixed(digits);
export const signed = (v: number, digits = 2) =>
  `${v >= 0 ? "+" : ""}${v.toFixed(digits)}`;
export const splitColors = {
  train: "#7655a8",
  dev: "#c77722",
  test: "#087f72",
};
