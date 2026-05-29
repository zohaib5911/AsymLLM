#ifndef APP_HPP
#define APP_HPP

#include <chrono>
#include "nn/nn-core.hpp"
#include "nn/nn-cpu.hpp"
#include "tokenizer.hpp"
#include "llm.hpp"

class AppCliArgs {
public:
    char *mode;
    NnUint nThreads;
    NnUint nBatches;
    bool info;
    bool help;

    // inference
    char *modelPath;
    char *tokenizerPath;
    char *prompt;
    NnFloatType syncType;
    NnUint nWorkers;
    char **workerHosts;
    NnUint *workerPorts;
    float temperature;
    float topp;
    NnUint steps;
    bool benchmark;
    bool equalHeads; // --equal-heads: skip benchmark, use original equal attention-head split
    unsigned long long seed;
    ChatTemplateType chatTemplateType;
    NnUint maxSeqLen;
    bool netTurbo;
    int gpuIndex;
    int gpuSegmentFrom;
    int gpuSegmentTo;

    // binding
    const char *host;
    NnUint port;

    static AppCliArgs parse(int argc, char **argv, bool hasMode);
    ~AppCliArgs();
};

typedef struct {
    NnUint position;
    NnUint batchSize; // 0 = stop signal
} LlmControlPacket;

// Per-node compute-capability record, populated by the pure-CPU matmul benchmark.
// One entry per node (index 0 = root, index i = worker on socket i-1).
struct NodeCapability {
    float benchmarkMs;   // median of 3 local matmul runs (pure CPU, no network)
    float perfScore;     // 1.0 / benchmarkMs
    float perfWeight;    // perfScore / sum(all perfScores), sums to 1.0 across nodes
    int   assignedHeads; // attention heads this node will process
};

class RootLlmInference {
public:
    float *logitsPipe;
    // Per-node state held on the root (Task 2). Owned by runInferenceApp, not freed here.
    NodeCapability *capabilities;
    NnUint nNodes;
private:
    float *tokenPipe;
    float *positionPipe;
    LlmHeader *header;
    NnNetExecution *execution;
    NnExecutor *executor;
    NnNetwork *network;
    LlmControlPacket controlPacket;
public:
    RootLlmInference(LlmNet *net, NnNetExecution *execution, NnExecutor *executor, NnNetwork *network);
    void setBatchSize(NnUint batchSize);
    void setPosition(NnUint position);
    void setToken(NnUint batchIndex, NnUint token);
    void forward();
    void finish();
};

class WorkerLlmInference {
public:
    bool isFinished;
private:
    float *positionPipe;
    NnNetExecution *execution;
    NnNetwork *network;
    LlmControlPacket controlPacket;
public:
    WorkerLlmInference(NnNetExecution *execution, NnNetwork *network);
    bool tryReadControlPacket();
};

typedef struct {
    AppCliArgs *args;
    LlmHeader *header;
    RootLlmInference *inference;
    Tokenizer *tokenizer;
    Sampler *sampler;
    NnNetwork *network;
    NnExecutor *executor;
    NodeCapability *nodeCapabilities; // per-node capabilities (Task 2/7), nullptr in single-node mode
    NnUint nNodes;
} AppInferenceContext;

void runInferenceApp(AppCliArgs *args, void (*handler)(AppInferenceContext *context));
void runWorkerApp(AppCliArgs *args);

// Task 7: called once per generated token from the inference loop. Records the
// per-forward sync-barrier time and, every REBALANCE_INTERVAL tokens, checks
// whether the live timing diverges enough from the benchmark split to warrant a
// re-balance, logging what changed.
#define REBALANCE_INTERVAL 200
void recordForwardTiming(AppInferenceContext *context, NnUint syncTimeUs);

#endif
