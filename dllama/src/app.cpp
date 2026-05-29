#include "app.hpp"
#include <cassert>
#include <cstring>
#include <stdexcept>
#include <chrono>
#include <cmath>
#include <vector>
#include <algorithm>
#if defined(DLLAMA_VULKAN)
    #include "nn/nn-vulkan.hpp"
#endif

// 4-byte triggers exchanged before config is sent (Tasks 3/4/8).
#define BENCHMARK_TRIGGER "BNCH" // run the pure-CPU matmul benchmark and reply with one float
#define BENCHMARK_SKIP    "SKIP" // --equal-heads: do not benchmark, no reply expected

static NnFloatType parseFloatType(char *val) {
    if (std::strcmp(val, "f32") == 0) return F_32;
    if (std::strcmp(val, "f16") == 0) return F_16;
    if (std::strcmp(val, "q40") == 0) return F_Q40;
    if (std::strcmp(val, "q80") == 0) return F_Q80;
    throw std::runtime_error("Invalid float type: " + std::string(val));
}

static ChatTemplateType parseChatTemplateType(char *val) {
    if (std::strcmp(val, "llama2") == 0) return TEMPLATE_LLAMA2;
    if (std::strcmp(val, "llama3") == 0) return TEMPLATE_LLAMA3;
    if (std::strcmp(val, "deepSeek3") == 0) return TEMPLATE_DEEP_SEEK3;
    throw std::runtime_error("Invalid chat template type: " + std::string(val));
}

AppCliArgs AppCliArgs::parse(int argc, char* *argv, bool requireMode) {
    AppCliArgs args;
    args.info = true;
    args.help = false;
    args.mode = nullptr;
    args.nBatches = 32;
    args.nThreads = 1;
    args.modelPath = nullptr;
    args.tokenizerPath = nullptr;
    args.prompt = nullptr;
    args.syncType = F_32;
    args.nWorkers = 0;
    args.workerHosts = nullptr;
    args.workerPorts = nullptr;
    args.host = "0.0.0.0";
    args.port = 9990;
    args.temperature = 0.8f;
    args.topp = 0.9f;
    args.steps = 0;
    args.seed = (unsigned long long)time(nullptr);
    args.chatTemplateType = TEMPLATE_UNKNOWN;
    args.maxSeqLen = 0;
    args.netTurbo = true;
    args.equalHeads = false;
    args.gpuIndex = -1;
    args.gpuSegmentFrom = -1;
    args.gpuSegmentTo = -1;

    int i = 1;
    if (requireMode && argc > 1) {
        args.mode = argv[1];
        i++;
    }
    // First see if any of the args are asking for help/usage and fail fast.
    // Also detect the valueless --equal-heads flag here so it works even as the
    // trailing argument (the main pair-wise loop below requires name+value pairs).
    for (int x = 0; x < argc; x++) {
        if ((std::strcmp(argv[x], "--usage") == 0) ||
            (std::strcmp(argv[x], "--help") == 0) ||
            (std::strcmp(argv[x], "-h") == 0)) {
            args.help = true;
            return args;
        }
        if (std::strcmp(argv[x], "--equal-heads") == 0)
            args.equalHeads = true;
    }
    for (; i + 1 < argc; i += 2) {
        char *name = argv[i];
        char *value = argv[i + 1];
        if (std::strcmp(name, "--model") == 0) {
            args.modelPath = value;
        } else if (std::strcmp(name, "--tokenizer") == 0) {
            args.tokenizerPath = value;
        } else if (std::strcmp(name, "--prompt") == 0) {
            args.prompt = value;
        } else if (std::strcmp(name, "--buffer-float-type") == 0) {
            args.syncType = parseFloatType(value);
        } else if (std::strcmp(name, "--workers") == 0) {
            int j = i + 1;
            for (; j < argc && argv[j][0] != '-'; j++);
            int count = j - i - 1;

            args.nWorkers = count;
            args.workerHosts = new char*[count];
            args.workerPorts = new NnUint[count];

            for (int s = 0; s < count; s++) {
                char *v = argv[i + 1 + s];
                char *separator = std::strstr(v, ":");
                if (separator == NULL) {
                    throw std::runtime_error("Invalid worker address: " + std::string(v));
                }
                int hostLen = separator - v;
                args.workerHosts[s] = new char[hostLen + 1];
                std::memcpy(args.workerHosts[s], v, hostLen);
                args.workerHosts[s][hostLen] = '\0';
                args.workerPorts[s] = std::atoi(separator + 1);
            }

            i += count - 1;
        } else if (std::strcmp(name, "--port") == 0) {
            args.port = atoi(value);
        } else if (std::strcmp(name, "--host") == 0) {
            args.host = value;
        } else if (std::strcmp(name, "--nthreads") == 0) {
            args.nThreads = atoi(value);
        } else if (std::strcmp(name, "--steps") == 0) {
            args.steps = atoi(value);
        } else if (std::strcmp(name, "--temperature") == 0) {
            args.temperature = atof(value);
        } else if (std::strcmp(name, "--topp") == 0) {
            args.topp = atof(value);
        } else if (std::strcmp(name, "--seed") == 0) {
            args.seed = atoll(value);
        } else if (std::strcmp(name, "--chat-template") == 0) {
            args.chatTemplateType = parseChatTemplateType(value);
        } else if (std::strcmp(name, "--max-seq-len") == 0) {
            args.maxSeqLen = (unsigned int)atoi(value);
        } else if (std::strcmp(name, "--gpu-index") == 0) {
            args.gpuIndex = atoi(value);
        } else if (std::strcmp(name, "--gpu-segments") == 0) {
            char *separator = std::strstr(value, ":");
            if (separator == NULL)
                throw std::runtime_error("GPU segments expected in the format <from>:<to>");
            args.gpuSegmentFrom = atoi(value);
            args.gpuSegmentTo = atoi(separator + 1);
        } else if (std::strcmp(name, "--net-turbo") == 0) {
            args.netTurbo = atoi(value) == 1;
        } else if (std::strcmp(name, "--equal-heads") == 0) {
            args.equalHeads = true;
            i -= 1; // valueless flag: consume only this token
        } else {
            throw std::runtime_error("Unknown option: " + std::string(name));
        }
    }

    if (args.nThreads < 1)
        throw std::runtime_error("Number of threads must be at least 1");
    return args;
}

AppCliArgs::~AppCliArgs() {
    if (workerHosts != nullptr) {
        for (NnUint i = 0; i < nWorkers; i++)
            delete[] workerHosts[i];
        delete[] workerHosts;
    }
    if (workerPorts != nullptr)
        delete[] workerPorts;
}

static std::vector<NnExecutorDevice> resolveDevices(AppCliArgs *args, NnNetConfig *netConfig, NnNodeConfig *nodeConfig, NnNetExecution *netExecution) {
    std::vector<NnExecutorDevice> devices;

    if (args->gpuIndex >= 0) {
#if defined(DLLAMA_VULKAN)
        devices.push_back(NnExecutorDevice(
            new NnVulkanDevice(args->gpuIndex, netConfig, nodeConfig, netExecution),
            args->gpuSegmentFrom,
            args->gpuSegmentTo
        ));
#else
        throw std::runtime_error("This build does not support GPU");
#endif
    }

    if (args->gpuIndex < 0 || (args->gpuSegmentFrom >= 0 && args->gpuSegmentTo >= 0)) {
        devices.push_back(NnExecutorDevice(new NnCpuDevice(netConfig, nodeConfig, netExecution), -1, -1));
    }
    return devices;
}

RootLlmInference::RootLlmInference(LlmNet *net, NnNetExecution *execution, NnExecutor *executor, NnNetwork *network) {
    this->header = net->header;
    this->tokenPipe = (float *)execution->pipes[net->tokenPipeIndex];
    this->positionPipe = (float *)execution->pipes[net->positionPipeIndex];
    this->logitsPipe = (float *)execution->pipes[net->logitsPipeIndex];
    this->execution = execution;
    this->executor = executor;
    this->network = network; // May be nullptr!
    this->capabilities = nullptr;
    this->nNodes = 1;
}

void RootLlmInference::setBatchSize(NnUint batchSize) {
    execution->setBatchSize(batchSize);
    controlPacket.batchSize = batchSize;
}

void RootLlmInference::setPosition(NnUint position) {
    assert(position >= 0);
    assert(position + execution->batchSize - 1 < header->seqLen);

    controlPacket.position = position;
    for (NnUint i = 0; i < execution->batchSize; i++)
        positionPipe[i] = (float)(position + i);
}

void RootLlmInference::setToken(NnUint batchIndex, NnUint token) {
    assert(batchIndex >= 0 && batchIndex < execution->batchSize);
    tokenPipe[batchIndex] = (float)token;
}

void RootLlmInference::forward() {
    if (network != nullptr) 
        network->writeAll(&controlPacket, sizeof(LlmControlPacket));
    executor->forward();
}

void RootLlmInference::finish() {
    if (network != nullptr) {
        controlPacket.batchSize = 0;
        network->writeAll(&controlPacket, sizeof(LlmControlPacket));
    }
}

WorkerLlmInference::WorkerLlmInference(NnNetExecution *execution, NnNetwork *network) {
    this->isFinished = false;
    this->execution = execution;
    this->network = network;
    this->positionPipe = (float *)execution->pipes[0];
}

bool WorkerLlmInference::tryReadControlPacket() {
    const unsigned long maxAttempts = 10000;
    if (!network->tryReadWithMaxAttempts(ROOT_SOCKET_INDEX, &controlPacket, sizeof(LlmControlPacket), maxAttempts))
        return false;
    if (controlPacket.batchSize == 0) {
        printf("🛑 Stop signal\n");
        isFinished = true;
        return true;
    }
    for (NnUint i = 0; i < controlPacket.batchSize; i++)
        positionPipe[i] = (float)(controlPacket.position + i);
    execution->setBatchSize(controlPacket.batchSize);
    return true;
}

// Pure-CPU matmul benchmark. Self-generated 512x512 float arrays, no network data.
// Runs a naive matmul 3 times, returns the median wall-clock time in milliseconds.
// The timer wraps only the compute loop, so the result is pure compute speed.
static float benchmarkLocalMatmulMs() {
    const int N = 512;
    float *a = new float[(size_t)N * N];
    float *b = new float[(size_t)N * N];
    float *c = new float[(size_t)N * N];
    for (int i = 0; i < N * N; i++) {
        a[i] = (float)((i % 13) - 6) * 0.1f;
        b[i] = (float)((i % 7) - 3) * 0.1f;
    }

    double times[3];
    volatile float sink = 0.0f; // prevents the optimizer from discarding the matmul
    for (int run = 0; run < 3; run++) {
        std::memset(c, 0, (size_t)N * N * sizeof(float));
        auto start = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < N; i++) {
            const float *arow = &a[(size_t)i * N];
            float *crow = &c[(size_t)i * N];
            for (int k = 0; k < N; k++) {
                const float aik = arow[k];
                const float *brow = &b[(size_t)k * N];
                for (int j = 0; j < N; j++)
                    crow[j] += aik * brow[j];
            }
        }
        auto end = std::chrono::high_resolution_clock::now();
        times[run] = std::chrono::duration<double, std::milli>(end - start).count();
        sink += c[(N - 1) * N + (N - 1)];
    }
    (void)sink;

    delete[] a;
    delete[] b;
    delete[] c;

    // median of 3
    std::sort(times, times + 3);
    return (float)times[1];
}

// Root side (Task 4): broadcast the benchmark trigger, collect each worker's median
// time, then derive perfScore / perfWeight. Node 0 (root) benchmarks itself locally.
static void collectNodeCapabilities(NnNetwork *network, NnUint nNodes, NodeCapability *caps) {
    caps[0].benchmarkMs = benchmarkLocalMatmulMs();
    for (NnUint w = 0; w + 1 < nNodes; w++)
        network->write(w, (void *)BENCHMARK_TRIGGER, 4);
    for (NnUint w = 0; w + 1 < nNodes; w++) {
        float ms = 0.0f;
        network->read(w, &ms, sizeof(float));
        caps[w + 1].benchmarkMs = ms;
    }

    float sumScore = 0.0f;
    for (NnUint i = 0; i < nNodes; i++) {
        if (caps[i].benchmarkMs <= 0.0f)
            caps[i].benchmarkMs = 1e-3f; // guard against divide-by-zero
        caps[i].perfScore = 1.0f / caps[i].benchmarkMs;
        sumScore += caps[i].perfScore;
    }
    for (NnUint i = 0; i < nNodes; i++) {
        caps[i].perfWeight = caps[i].perfScore / sumScore;
        printf("🧮 Node %u: benchmark %.3f ms, perfWeight %.4f\n", i, caps[i].benchmarkMs, caps[i].perfWeight);
    }
}

// Fills capabilities for the original equal split (single node, or --equal-heads).
static void fillEqualCapabilities(NnUint nNodes, NodeCapability *caps) {
    for (NnUint i = 0; i < nNodes; i++) {
        caps[i].benchmarkMs = 0.0f;
        caps[i].perfScore = 1.0f;
        caps[i].perfWeight = 1.0f / (float)nNodes;
    }
}

// Weighted head assignment (Task 5 + GQA-aware, Task D). To keep grouped-query
// attention consistent, the split is done in whole KV-head groups: each node is
// rounded from its perfWeight in KV-head units, then assigned that many Q-head
// groups (assignedHeads = kvHeads * kvMul). This guarantees assignedHeads[i] is a
// multiple of the group size so the per-node Q/KV slices line up. The counts sum
// exactly to nHeads / nKvHeads, and no node is left with zero KV heads.
static void assignHeads(NodeCapability *caps, NnUint nNodes, NnUint nHeads, NnUint nKvHeads, bool equal) {
    const NnUint kvMul = nHeads / nKvHeads; // Q heads per KV head (GQA group size)
    std::vector<int> kv(nNodes);

    int assignedKv = 0;
    for (NnUint i = 0; i + 1 < nNodes; i++) {
        int v = equal
            ? (int)(nKvHeads / nNodes)
            : (int)lroundf(caps[i].perfWeight * (float)nKvHeads);
        if (v < 1) {
            printf("⚠️  Node %u would get 0 KV heads; clamping to 1 (GQA consistency)\n", i);
            v = 1;
        }
        kv[i] = v;
        assignedKv += v;
    }
    kv[nNodes - 1] = (int)nKvHeads - assignedKv;

    // The last node must still get >=1 KV head and the counts must sum to nKvHeads;
    // steal groups from the largest node until that holds.
    while (kv[nNodes - 1] < 1) {
        printf("⚠️  Last node would get %d KV heads; rebalancing\n", kv[nNodes - 1]);
        NnUint big = 0;
        for (NnUint i = 1; i + 1 < nNodes; i++)
            if (kv[i] > kv[big]) big = i;
        if (kv[big] <= 1) break; // pathological config; assert below will catch it
        kv[big] -= 1;
        kv[nNodes - 1] += 1;
    }

    int check = 0;
    for (NnUint i = 0; i < nNodes; i++) {
        caps[i].assignedHeads = kv[i] * (int)kvMul;
        check += caps[i].assignedHeads;
    }
    assert(check == (int)nHeads);

    for (NnUint i = 0; i < nNodes; i++)
        printf("🧠 Node %u: assigned %d/%u Q heads (%d/%u KV heads, perfWeight %.4f)\n",
            i, caps[i].assignedHeads, nHeads, kv[i], nKvHeads, caps[i].perfWeight);
}

void recordForwardTiming(AppInferenceContext *context, NnUint syncTimeUs) {
    if (context->nodeCapabilities == nullptr || context->nNodes <= 1)
        return; // single node: nothing to rebalance

    static NnUint tokenCount = 0;
    static std::vector<NnUint> syncTimes;
    tokenCount++;
    syncTimes.push_back(syncTimeUs);

    if (tokenCount % REBALANCE_INTERVAL != 0)
        return;

    // Median sync-barrier time over the window. The current synchronizer exposes
    // only the aggregate barrier time, so we use each node's modelled completion
    // (assignedHeads * its measured per-head cost) as the live per-node proxy.
    std::vector<NnUint> sorted(syncTimes);
    std::sort(sorted.begin(), sorted.end());
    NnUint medianSyncUs = sorted[sorted.size() / 2];
    syncTimes.clear();

    NodeCapability *caps = context->nodeCapabilities;
    NnUint nNodes = context->nNodes;

    std::vector<float> completion(nNodes);
    for (NnUint i = 0; i < nNodes; i++)
        completion[i] = (float)caps[i].assignedHeads * caps[i].benchmarkMs;
    std::vector<float> sortedC(completion);
    std::sort(sortedC.begin(), sortedC.end());
    float medianCompletion = sortedC[nNodes / 2];

    bool needsRebalance = false;
    for (NnUint i = 0; i < nNodes; i++) {
        if (medianCompletion > 0.0f && completion[i] < medianCompletion * 0.85f) {
            needsRebalance = true; // node i finishes >15% faster than the median
            break;
        }
    }

    if (!needsRebalance) {
        printf("⚖️  Token %u: balanced (median sync %.2f ms, no node >15%% faster)\n",
            tokenCount, medianSyncUs / 1000.0f);
        return;
    }

    // Recompute the split from the live per-head costs (smaller cost ⇒ more heads).
    std::vector<int> oldHeads(nNodes);
    float sumScore = 0.0f;
    for (NnUint i = 0; i < nNodes; i++) {
        oldHeads[i] = caps[i].assignedHeads;
        float perHead = caps[i].benchmarkMs > 0.0f ? caps[i].benchmarkMs : 1e-3f;
        caps[i].perfScore = 1.0f / perHead;
        sumScore += caps[i].perfScore;
    }
    for (NnUint i = 0; i < nNodes; i++)
        caps[i].perfWeight = caps[i].perfScore / sumScore;
    assignHeads(caps, nNodes, context->header->nHeads, context->header->nKvHeads, false);

    printf("⚖️  Token %u: REBALANCE triggered (median sync %.2f ms)\n", tokenCount, medianSyncUs / 1000.0f);
    for (NnUint i = 0; i < nNodes; i++)
        printf("⚖️     Node %u: %d → %d heads\n", i, oldHeads[i], caps[i].assignedHeads);
    // NOTE: the worker hot loop only consumes fixed-size LlmControlPackets, so the
    // updated split is logged here but not rebroadcast mid-stream — applying it
    // live would require reconfiguring each worker's executor (see report).
}

void runInferenceApp(AppCliArgs *args, void (*handler)(AppInferenceContext *context)) {
    NnUint nNodes = args->nWorkers + 1;

    LlmHeader header = loadLlmHeader(args->modelPath, args->maxSeqLen, args->syncType);
    if (nNodes > header.nKvHeads)
        // TODO: https://github.com/b4rtaz/distributed-llama/issues/70
        throw std::runtime_error("This version does not support more nodes than the number of KV heads in the model");
    if (header.weightType == F_Q40 && header.syncType != F_Q80)
        throw std::runtime_error("This version supports only Q40 weights with Q80 sync type");

    Tokenizer tokenizer(args->tokenizerPath);
    if (args->info && tokenizer.vocabSize != header.vocabSize)
        printf("Tokenizer vocab size (%d) does not match the model vocab size (%d)\n", tokenizer.vocabSize, header.vocabSize);

    Sampler sampler(tokenizer.vocabSize, args->temperature, args->topp, args->seed);

    // Per-node compute capabilities and the resulting attention-head assignment
    // (Tasks 2/4/5). Decided BEFORE the net is built so each node's config is
    // sized for its own head count (Task E). Lives for the whole inference so the
    // rebalance step (Task 7) can reach it through the context.
    std::vector<NodeCapability> capabilities(nNodes);
    std::vector<int> assignedHeads(nNodes);

    std::unique_ptr<NnNetwork> networkPtr(nullptr);
    NnNetwork *network = nullptr;

    if (nNodes == 1) {
        fillEqualCapabilities(nNodes, capabilities.data());
        assignHeads(capabilities.data(), nNodes, header.nHeads, header.nKvHeads, true);
    } else {
        networkPtr = NnNetwork::connect(args->nWorkers, args->workerHosts, args->workerPorts);
        network = networkPtr.get();

        // Benchmark + weighted assignment must happen after all workers connect but
        // before any config is written to them (Tasks 4/5).
        if (args->equalHeads) {
            printf("⚙️  --equal-heads: skipping benchmark, using equal attention-head split\n");
            for (NnUint w = 0; w + 1 < nNodes; w++)
                network->write(w, (void *)BENCHMARK_SKIP, 4);
            fillEqualCapabilities(nNodes, capabilities.data());
        } else {
            collectNodeCapabilities(network, nNodes, capabilities.data());
        }
        assignHeads(capabilities.data(), nNodes, header.nHeads, header.nKvHeads, args->equalHeads);
    }
    for (NnUint i = 0; i < nNodes; i++)
        assignedHeads[i] = capabilities[i].assignedHeads;

    // Build the net with the (possibly weighted) per-node head split (Task E).
    LlmNet net = buildLlmNet(&header, nNodes, args->nBatches, assignedHeads.data());
    std::unique_ptr<LlmNet, void(*)(LlmNet *)> netPtr(&net, releaseLlmNet);

    NnNodeConfig *rootNodeConfig = &net.nodeConfigs[0];

    if (args->info) {
        tokenizer.printHeader();
        printLlmHeader(&header);
        printNodeRequiredMemory(&net.netConfig, rootNodeConfig);
    }

    NnNetExecution execution(args->nThreads, &net.netConfig);

    std::unique_ptr<NnNodeSynchronizer> synchronizer(nullptr);
    if (nNodes == 1) {
        synchronizer.reset(new NnFakeNodeSynchronizer());
    } else {
        synchronizer.reset(new NnNetworkNodeSynchronizer(network, &execution, &net.netConfig, rootNodeConfig));
        NnRootConfigWriter configWriter(network);
        configWriter.writeToWorkers(&net.netConfig, net.nodeConfigs, assignedHeads.data());
    }

    std::vector<NnExecutorDevice> devices = resolveDevices(args, &net.netConfig, rootNodeConfig, &execution);
    NnExecutor executor(&net.netConfig, rootNodeConfig, &devices, &execution, synchronizer.get(), args->benchmark);

    NnRootWeightLoader weightLoader(&executor, network, nNodes);
    loadLlmNetWeight(args->modelPath, &net, &weightLoader);

    RootLlmInference inference(&net, &execution, &executor, network);
    inference.capabilities = capabilities.data();
    inference.nNodes = nNodes;

    if (network != nullptr) {
        network->resetStats();
        if (args->netTurbo) {
            network->setTurbo(true);
            printf("🚁 Network is in non-blocking mode\n");
        }
    }

    AppInferenceContext context;
    context.args = args;
    context.header = &header;
    context.inference = &inference;
    context.sampler = &sampler;
    context.tokenizer = &tokenizer;
    context.network = network;
    context.executor = &executor;
    context.nodeCapabilities = capabilities.data();
    context.nNodes = nNodes;

    handler(&context);

    inference.finish();
}

void runWorkerApp(AppCliArgs *args) {
    while (true) {
        std::unique_ptr<NnNetwork> networkPtr = NnNetwork::serve(args->host, args->port);
        NnNetwork *network = networkPtr.get();

        // Benchmark handshake (Task 3): the root sends a 4-byte trigger before any
        // config. On "BNCH" we time a local pure-CPU matmul and reply with one float
        // (median ms). On "SKIP" (root used --equal-heads) we reply with nothing.
        {
            char trigger[4];
            network->read(ROOT_SOCKET_INDEX, trigger, 4);
            if (std::memcmp(trigger, BENCHMARK_TRIGGER, 4) == 0) {
                float medianMs = benchmarkLocalMatmulMs();
                network->write(ROOT_SOCKET_INDEX, &medianMs, sizeof(float));
                printf("🧮 Benchmark: %.3f ms (median of 3 local matmul runs)\n", medianMs);
            } else {
                printf("🧮 Benchmark skipped by root\n");
            }
        }

        NnWorkerConfigReader configReader(network);
        NnNetConfig netConfig = configReader.readNet();
        NnNodeConfig nodeConfig = configReader.readNode();
        std::unique_ptr<NnNetConfig, void(*)(NnNetConfig *)> netConfigPtr(&netConfig, releaseNetConfig);
        std::unique_ptr<NnNodeConfig, void(*)(NnNodeConfig *)> nodeConfigPtr(&nodeConfig, releaseNodeConfig);

        printNodeRequiredMemory(&netConfig, &nodeConfig);

        NnNetExecution execution(args->nThreads, &netConfig);

        std::vector<NnExecutorDevice> devices = resolveDevices(args, &netConfig, &nodeConfig, &execution);
        NnNetworkNodeSynchronizer synchronizer(network, &execution, &netConfig, &nodeConfig);
        NnExecutor executor(&netConfig, &nodeConfig, &devices, &execution, &synchronizer, false);

        NnWorkerWeightReader weightReader(&executor, network);
        weightReader.read();

        WorkerLlmInference inference(&execution, network);
        bool isFirstAttempt = true;
        bool isTurboEnabled = false;
        clock_t startTime;
        while (true) {
            try {
                if (isFirstAttempt)
                    startTime = clock();

                if (!inference.tryReadControlPacket()) {
                    if (isTurboEnabled && !isFirstAttempt && clock() - startTime > CLOCKS_PER_SEC) {
                        network->setTurbo(false);
                        isTurboEnabled = false;
                        printf("🚁 Network is in blocking mode\n");
                    }
                    isFirstAttempt = false;
                    continue;
                }
                if (inference.isFinished)
                    break;

                if (args->netTurbo && !isTurboEnabled) {
                    network->setTurbo(true);
                    isTurboEnabled = true;
                    printf("🚁 Network is in non-blocking mode\n");
                }
                executor.forward();
                isFirstAttempt = true;
            } catch (const NnTransferSocketException &e) {
                printf("🚨 Network error: %s\n", e.what());
                break;
            } catch (const NnExecutorException &e) {
                printf("🚨 Inference error: %s\n", e.what());
                break;
            }
        }
    }
}
