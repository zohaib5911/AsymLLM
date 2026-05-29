#include <libssh/libssh.h>
#include <nlohmann/json.hpp>

#include <fstream>
#include <iostream>
#include <sstream>
#include <vector>
#include <string>
#include <algorithm>
#include <filesystem>
#include <unistd.h>

// libssh marks ssh_channel_get_exit_status as deprecated but provides no
// clean replacement yet — suppress the warning explicitly
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
inline int safe_exit_status(ssh_channel ch) {
    return ssh_channel_get_exit_status(ch);
}

// libssh's ssh_scp_* API is marked deprecated in newer releases but no
// drop-in replacement is offered for raw scp transfers — wrap the calls
// so the suppression is local to these thin shims.
inline ssh_scp safe_scp_new(ssh_session s, int mode, const char* loc) {
    return ssh_scp_new(s, mode, loc);
}
inline int  safe_scp_init     (ssh_scp s)                          { return ssh_scp_init(s); }
inline int  safe_scp_close    (ssh_scp s)                          { return ssh_scp_close(s); }
inline void safe_scp_free     (ssh_scp s)                          { ssh_scp_free(s); }
inline int  safe_scp_push_file(ssh_scp s, const char* n, size_t sz, int p) {
    return ssh_scp_push_file(s, n, sz, p);
}
inline int  safe_scp_write    (ssh_scp s, const void* b, size_t n) {
    return ssh_scp_write(s, b, n);
}
#pragma GCC diagnostic pop

using json = nlohmann::json;
namespace fs = std::filesystem;

struct CommandResult {
    std::string output;
    std::string stderr_output;
    int         exit_code = -1;
    bool        success   = false;
};

CommandResult runCommand(ssh_session        session,
                         const std::string& command,
                         const std::string& sudo_pass = "") {

    CommandResult result;

    ssh_channel channel = ssh_channel_new(session);
    if (!channel) return result;

    if (ssh_channel_open_session(channel) != SSH_OK) {
        ssh_channel_free(channel);
        return result;
    }

    // If command contains sudo and we have a password,
    // rewrite it to pipe the password via echo | sudo -S
    std::string final_cmd = command;
    if (!sudo_pass.empty()) {
        std::string low = command;
        std::transform(low.begin(), low.end(), low.begin(), ::tolower);
        if (low.find("sudo") != std::string::npos) {
            // Replace every "sudo" with "echo '<pass>' | sudo -S"
            // We do a simple prefix wrap: run the whole thing under
            // SUDO_ASKPASS trick via env, cleanest cross-distro way
            final_cmd = "echo '" + sudo_pass + "' | sudo -S bash -c '" + command + "'";
        } else {
            final_cmd = "bash -c '" + command + "'";
        }
    } else {
        final_cmd = "bash -c '" + command + "'";
    }

    if (ssh_channel_request_exec(channel, final_cmd.c_str()) != SSH_OK) {
        ssh_channel_free(channel);
        return result;
    }

    char buffer[4096];
    int  nbytes;

    std::stringstream ss_out;
    // Use a timeout so background/long-running processes don't block forever
    while ((nbytes = ssh_channel_read_timeout(channel, buffer, sizeof(buffer), 0, 5000)) > 0)
        ss_out.write(buffer, nbytes);

    std::stringstream ss_err;
    while ((nbytes = ssh_channel_read_timeout(channel, buffer, sizeof(buffer), 1, 1000)) > 0)
        ss_err.write(buffer, nbytes);

    ssh_channel_send_eof(channel);

    result.exit_code     = safe_exit_status(channel);
    result.success       = (result.exit_code == 0);
    result.output        = ss_out.str();
    result.stderr_output = ss_err.str();

    ssh_channel_close(channel);
    ssh_channel_free(channel);

    return result;
}

// ─────────────────────────────────────────────────────────
// Short one-liner reason. If nothing matches, show raw output.
// ─────────────────────────────────────────────────────────
std::string shortReason(const std::string& err) {

    struct Hint { const char* keyword; const char* msg; };

    static const Hint hints[] = {
        { "g++",                    "g++ (C++ compiler) not installed — run: sudo apt install build-essential" },
        { "c++",                    "C++ compiler not installed — run: sudo apt install build-essential" },
        { "make: command",          "make not installed — run: sudo apt install build-essential" },
        { "no rule to make",        "make failed — source files not found, clone may have failed" },
        { "cmake",                  "cmake not installed — run: sudo apt install cmake" },
        { "error:",                 "build error — check source or missing dependency" },
        { "unable to locate",       "package not found — run apt update first" },
        { "e: could not",           "apt error — try running apt update first" },
        { "dpkg",                   "dpkg/apt error — package manager issue" },
        { "sudo:",                  "sudo failed — user not in sudoers or wrong password" },
        { "incorrect password",     "sudo failed — wrong password" },
        { "git: command",           "git not installed — run: sudo apt install git" },
        { "repository not found",   "git repo not found — check the URL" },
        { "already exists",         "directory already exists — delete it or the clone was skipped" },
        { "python3: command",       "python3 not installed — run: sudo apt install python3" },
        { "python: command",        "python not installed — run: sudo apt install python3" },
        { "pip: command",           "pip not installed — run: sudo apt install python3-pip" },
        { "curl: command",          "curl not installed — run: sudo apt install curl" },
        { "wget: command",          "wget not installed — run: sudo apt install wget" },
        { "permission denied",      "permission denied — check sudo or file permissions" },
        { "operation not permitted","operation not permitted — try sudo" },
        { "no such file",           "path or file not found — check install_path" },
        { "not found",              "command not found — tool not installed" },
        { "cannot find",            "missing file or library" },
        { "undefined reference",    "linker error — missing library" },
        { "ld returned",            "linker failed — missing library or wrong flags" },
        { "no space left",          "disk full — free up space and retry" },
        { "cannot allocate",        "out of memory" },
        { "could not resolve",      "DNS error — no internet connection?" },
        { "connection timed",       "connection timed out — check network" },
        { "connection refused",     "connection refused — is the service running?" },
        { "network is unreachable", "network unreachable — check network settings" },
    };

    std::string low = err;
    std::transform(low.begin(), low.end(), low.begin(), ::tolower);

    for (const auto& h : hints)
        if (low.find(h.keyword) != std::string::npos)
            return h.msg;

    return "";   // empty = show raw output
}

void printResult(const std::string& label, const CommandResult& res) {
    std::cout << "\n┌─ " << label << "\n";

    if (res.success) {
        if (!res.output.empty())
            std::cout << res.output;
        std::cout << "└─ ✅ OK\n";
    } else {
        std::string combined = res.stderr_output + res.output;
        std::string reason   = shortReason(combined);

        if (!reason.empty()) {
            std::cout << "└─ ❌ FAILED — " << reason << "\n";
        } else {
            // Nothing matched — show the actual output so you always know what happened
            if (!combined.empty())
                std::cout << "│  " << combined << "\n";
            else
                std::cout << "│  (no output)\n";
            std::cout << "└─ ❌ FAILED (exit " << res.exit_code << ")\n";
        }
    }
}

bool connectAndAuth(ssh_session        session,
                    const std::string& ip,
                    const std::string& user,
                    const std::string& pass,
                    int                port = 22) {

    ssh_options_set(session, SSH_OPTIONS_HOST, ip.c_str());
    ssh_options_set(session, SSH_OPTIONS_USER, user.c_str());
    ssh_options_set(session, SSH_OPTIONS_PORT, &port);

    if (ssh_connect(session) != SSH_OK) {
        std::cerr << "[ERROR] Connection failed: " << ssh_get_error(session) << "\n";
        return false;
    }

    if (ssh_userauth_password(session, nullptr, pass.c_str()) != SSH_AUTH_SUCCESS) {
        std::cerr << "[ERROR] Auth failed: " << ssh_get_error(session) << "\n";
        ssh_disconnect(session);
        return false;
    }

    return true;
}

// ─────────────────────────────────────────────────────────
// OS / package manager detection
// ─────────────────────────────────────────────────────────
std::string detectPackageManager(ssh_session session, const std::string& sudo_pass) {
    CommandResult res = runCommand(session, "cat /etc/os-release | grep ^ID=", sudo_pass);

    std::string out = res.output;
    std::transform(out.begin(), out.end(), out.begin(), ::tolower);

    std::string pm = "apt";   // default fallback

    if (out.find("ubuntu")   != std::string::npos ||
        out.find("debian")   != std::string::npos ||
        out.find("raspbian") != std::string::npos) {
        pm = "apt";
    } else if (out.find("arch")    != std::string::npos ||
               out.find("manjaro") != std::string::npos) {
        pm = "pacman";
    } else if (out.find("fedora") != std::string::npos ||
               out.find("rhel")   != std::string::npos ||
               out.find("centos") != std::string::npos) {
        pm = "dnf";
    } else if (out.find("opensuse") != std::string::npos) {
        pm = "zypper";
    }

    std::cout << "📦 Package manager detected: " << pm << "\n";
    return pm;
}

// ─────────────────────────────────────────────────────────
// Make sure g++, make, cmake are installed
// ─────────────────────────────────────────────────────────
void ensureDependencies(ssh_session        session,
                        const std::string& pkg_manager,
                        const std::string& sudo_pass) {

    std::string install_cmd;
    if (pkg_manager == "apt")
        install_cmd = "sudo apt-get install -y build-essential cmake";
    else if (pkg_manager == "pacman")
        install_cmd = "sudo pacman -Sy --noconfirm base-devel cmake";
    else if (pkg_manager == "dnf")
        install_cmd = "sudo dnf install -y gcc-c++ make cmake";
    else if (pkg_manager == "zypper")
        install_cmd = "sudo zypper install -y gcc-c++ make cmake";
    else
        install_cmd = "sudo apt-get install -y build-essential cmake";

    const std::vector<std::string> tools = { "g++", "make", "cmake" };

    for (const auto& tool : tools) {
        CommandResult chk = runCommand(session, "which " + tool, sudo_pass);

        CommandResult fake;
        fake.success = true;
        fake.output  = "found: " + (chk.output.empty() ? std::string("(none)") : chk.output);

        if (chk.success && !chk.output.empty()) {
            printResult("Check " + tool, fake);
        } else {
            std::cout << "\n┌─ Installing " << tool << " (via " << pkg_manager << ")\n";
            CommandResult inst = runCommand(session, install_cmd, sudo_pass);
            printResult("Install " + tool, inst);
        }
    }
}

// ─────────────────────────────────────────────────────────
// Exclude-matching helper for SCP source transfer
// ─────────────────────────────────────────────────────────
static bool isExcluded(const fs::path&                 rel_path,
                       const std::vector<std::string>& excludes) {

    for (const auto& comp : rel_path) {
        std::string part = comp.string();
        for (const auto& pat : excludes) {
            if (part == pat) return true;
            // *.ext glob
            if (pat.size() >= 2 && pat[0] == '*' && pat[1] == '.') {
                std::string ext = pat.substr(1);
                if (part.size() >= ext.size() &&
                    part.compare(part.size() - ext.size(), ext.size(), ext) == 0)
                    return true;
            }
        }
    }
    return false;
}

// ─────────────────────────────────────────────────────────
// SCP transfer of the dllama source tree
// ─────────────────────────────────────────────────────────
bool scpSourceFolder(ssh_session                     session,
                     const std::string&              local_path,
                     const std::string&              remote_path,
                     const std::vector<std::string>& excludes,
                     const std::string&              sudo_pass) {

    // Already present?
    CommandResult chk = runCommand(session, "test -f " + remote_path + "/Makefile", sudo_pass);
    if (chk.success) {
        std::cout << "\n┌─ SCP source\n";
        std::cout << "└─ ⏭️  SKIPPED — source already present\n";
        return true;
    }

    // Make sure remote dir exists
    runCommand(session, "mkdir -p " + remote_path, sudo_pass);

    // Collect files honoring excludes and the .o/.log/.bin skip list
    std::vector<fs::path> files;
    std::error_code ec;
    for (auto it = fs::recursive_directory_iterator(local_path, ec);
         it != fs::recursive_directory_iterator(); it.increment(ec)) {
        if (ec) break;
        if (!it->is_regular_file()) continue;

        fs::path rel = fs::relative(it->path(), local_path);
        if (isExcluded(rel, excludes)) continue;

        std::string ext = it->path().extension().string();
        if (ext == ".o" || ext == ".log" || ext == ".bin") continue;

        files.push_back(it->path());
    }

    std::cout << "Transferring source... " << files.size() << " files\n";

    bool all_ok   = true;
    int  ok_count = 0;

    for (const auto& f : files) {
        fs::path rel        = fs::relative(f, local_path);
        fs::path remote_full = fs::path(remote_path) / rel;
        fs::path remote_dir  = remote_full.parent_path();

        // Ensure parent exists on remote
        runCommand(session, "mkdir -p " + remote_dir.string(), sudo_pass);

        // Read local file
        std::ifstream in(f, std::ios::binary | std::ios::ate);
        if (!in) { all_ok = false; continue; }
        std::streamsize sz = in.tellg();
        if (sz < 0) { all_ok = false; continue; }
        in.seekg(0);

        std::vector<char> buf(static_cast<size_t>(sz));
        if (sz > 0) in.read(buf.data(), sz);
        in.close();

        ssh_scp scp = safe_scp_new(session, SSH_SCP_WRITE, remote_dir.string().c_str());
        if (!scp) { all_ok = false; continue; }
        if (safe_scp_init(scp) != SSH_OK) {
            safe_scp_free(scp);
            all_ok = false;
            continue;
        }

        std::string fname = remote_full.filename().string();
        if (safe_scp_push_file(scp, fname.c_str(),
                               static_cast<size_t>(sz), 0644) != SSH_OK) {
            all_ok = false;
        } else if (sz > 0 &&
                   safe_scp_write(scp, buf.data(), static_cast<size_t>(sz)) != SSH_OK) {
            all_ok = false;
        } else {
            ok_count++;
        }

        safe_scp_close(scp);
        safe_scp_free(scp);
    }

    CommandResult fake;
    fake.success = all_ok;
    fake.output  = std::to_string(ok_count) + " of " +
                   std::to_string(files.size()) + " files transferred\n";
    fake.exit_code = all_ok ? 0 : 1;
    printResult("SCP source", fake);

    return all_ok;
}

// ─────────────────────────────────────────────────────────
// SCP transfer of the model file
// ─────────────────────────────────────────────────────────
bool scpModelFile(ssh_session        session,
                  const std::string& local_model_path,
                  const std::string& remote_model_path,
                  const std::string& model_filename,
                  const std::string& sudo_pass) {

    CommandResult chk = runCommand(session, "test -f " + remote_model_path, sudo_pass);
    if (chk.success) {
        std::cout << "\n┌─ SCP model\n";
        std::cout << "└─ ⏭️  SKIPPED — model already present\n";
        return true;
    }

    fs::path remote_dir = fs::path(remote_model_path).parent_path();
    runCommand(session, "mkdir -p " + remote_dir.string(), sudo_pass);

    std::ifstream in(local_model_path, std::ios::binary | std::ios::ate);
    if (!in) {
        CommandResult fake;
        fake.success = false;
        fake.stderr_output = "cannot open local model: " + local_model_path;
        printResult("SCP model", fake);
        return false;
    }
    std::streamsize total = in.tellg();
    in.seekg(0);

    ssh_scp scp = safe_scp_new(session, SSH_SCP_WRITE, remote_dir.string().c_str());
    if (!scp || safe_scp_init(scp) != SSH_OK) {
        if (scp) safe_scp_free(scp);
        CommandResult fake;
        fake.success = false;
        fake.stderr_output = std::string("scp init failed: ") + ssh_get_error(session);
        printResult("SCP model", fake);
        return false;
    }

    if (safe_scp_push_file(scp, model_filename.c_str(),
                           static_cast<size_t>(total), 0644) != SSH_OK) {
        safe_scp_close(scp);
        safe_scp_free(scp);
        CommandResult fake;
        fake.success = false;
        fake.stderr_output = std::string("scp push_file failed: ") + ssh_get_error(session);
        printResult("SCP model", fake);
        return false;
    }

    const size_t CHUNK      = 64 * 1024;
    std::vector<char> buf(CHUNK);
    size_t transferred      = 0;
    size_t last_report_mb   = 0;
    size_t total_mb         = static_cast<size_t>(total) / (1024 * 1024);
    bool   ok               = true;

    while (in.read(buf.data(), CHUNK) || in.gcount() > 0) {
        std::streamsize n = in.gcount();
        if (safe_scp_write(scp, buf.data(), static_cast<size_t>(n)) != SSH_OK) {
            ok = false;
            break;
        }
        transferred += static_cast<size_t>(n);

        size_t mb = transferred / (1024 * 1024);
        if (mb >= last_report_mb + 100) {
            std::cout << "Transferring model... " << mb << " MB / " << total_mb << " MB\n";
            last_report_mb = mb;
        }
    }

    safe_scp_close(scp);
    safe_scp_free(scp);

    CommandResult fake;
    fake.success = ok;
    fake.output  = "transferred " + std::to_string(transferred / (1024 * 1024)) +
                   " MB\n";
    fake.exit_code = ok ? 0 : 1;
    printResult("SCP model", fake);

    return ok;
}

// ─────────────────────────────────────────────────────────
// Build dllama on the remote
// ─────────────────────────────────────────────────────────
bool buildDllama(ssh_session        session,
                 const std::string& install_path,
                 const std::string& sudo_pass) {

    CommandResult chk = runCommand(session, "test -f " + install_path + "/dllama", sudo_pass);
    if (chk.success) {
        std::cout << "\n┌─ Build dllama\n";
        std::cout << "└─ ⏭️  SKIPPED — binary already built\n";
        return true;
    }

    CommandResult res = runCommand(session,
                                   "cd " + install_path + " && make dllama",
                                   sudo_pass);
    printResult("Build dllama", res);
    return res.success;
}

// ─────────────────────────────────────────────────────────
// Launch a worker
// ─────────────────────────────────────────────────────────
bool startWorker(ssh_session        session,
                 const std::string& install_path,
                 int                port,
                 int                nthreads,
                 const std::string& sudo_pass) {

    std::string cmd = "cd " + install_path +
                      " && nohup ./dllama worker"
                      " --port "     + std::to_string(port) +
                      " --nthreads " + std::to_string(nthreads) +
                      " > worker.log 2>&1 &";

    CommandResult res = runCommand(session, cmd, sudo_pass);
    printResult("Start worker", res);

    sleep(2);

    CommandResult chk = runCommand(session, "pgrep -x dllama", sudo_pass);
    if (chk.success && !chk.output.empty()) {
        std::cout << "   🟢 WORKER PID: " << chk.output;
        return true;
    }

    CommandResult log = runCommand(session,
                                   "tail -5 " + install_path + "/worker.log",
                                   sudo_pass);
    std::cout << "   🔴 WORKER NOT RUNNING — last log:\n" << log.output << "\n";
    return false;
}

// ─────────────────────────────────────────────────────────
// Launch the root inference process
// ─────────────────────────────────────────────────────────
bool startRoot(ssh_session                     session,
               const std::string&              install_path,
               const std::string&              model_remote_path,
               const std::vector<std::string>& worker_ips,
               const std::vector<int>&         worker_ports,
               int                             nthreads,
               const std::string&              sudo_pass) {

    std::string workers_arg;
    for (size_t i = 0; i < worker_ips.size(); ++i) {
        if (!workers_arg.empty()) workers_arg += " ";
        workers_arg += "--workers " + worker_ips[i] + ":" +
                       std::to_string(worker_ports[i]);
    }

    std::string cmd = "cd " + install_path +
                      " && nohup ./dllama inference"
                      " --model "    + model_remote_path +
                      " --nthreads " + std::to_string(nthreads) +
                      " " + workers_arg +
                      " > root.log 2>&1 &";

    CommandResult res = runCommand(session, cmd, sudo_pass);
    printResult("Start root", res);

    sleep(3);

    CommandResult chk = runCommand(session, "pgrep -x dllama", sudo_pass);
    if (chk.success && !chk.output.empty()) {
        std::cout << "   🟢 ROOT PID: " << chk.output;
        return true;
    }

    CommandResult log = runCommand(session,
                                   "tail -5 " + install_path + "/root.log",
                                   sudo_pass);
    std::cout << "   🔴 ROOT NOT RUNNING — last log:\n" << log.output << "\n";
    return false;
}

int main(int argc, char* argv[]) {

    std::string config_path = (argc > 1) ? argv[1] : "config.json";

    std::ifstream file(config_path);
    if (!file.is_open()) {
        std::cerr << "[ERROR] Cannot open " << config_path << "\n";
        return 1;
    }

    json config;
    try { file >> config; }
    catch (const json::parse_error& e) {
        std::cerr << "[ERROR] JSON parse error: " << e.what() << "\n";
        return 1;
    }

    // ── Top-level model + source blocks ───────────────────────────────────
    json model_cfg  = config["model"];
    json source_cfg = config["source"];

    std::string model_local_path  = model_cfg["local_path"];
    std::string model_remote_path = model_cfg["remote_path"];
    std::string model_filename    = model_cfg["filename"];

    std::string source_local_path  = source_cfg["local_path"];
    std::string source_remote_path = source_cfg["remote_path"];
    std::vector<std::string> excludes =
        source_cfg["exclude"].get<std::vector<std::string>>();

    // ── Split systems by role ─────────────────────────────────────────────
    std::vector<json> workers, roots;
    for (auto& sys : config["systems"]) {
        std::string role = sys.value("role", "worker");
        if (role == "root") roots.push_back(sys);
        else                workers.push_back(sys);
    }

    std::vector<std::string> worker_ips;
    std::vector<int>         worker_ports;

    auto processSystem = [&](const json& sys, bool is_root) {

        std::string name         = sys.value("name", "unknown");
        std::string ip           = sys["ip"];
        std::string user         = sys["username"];
        std::string pass         = sys["password"];
        int         port         = sys.value("port", 22);
        std::string install_path = sys.value("install_path", source_remote_path);
        std::string sudo_pass    = sys.value("sudo_password", pass);

        std::string role          = sys.value("role", "worker");
        int         dllama_port   = sys.value("dllama_port", 9999);
        int         nthreads      = sys.value("nthreads", 4);
        bool        receive_model = sys.value("receive_model", true);

        std::cout << "\n╔══════════════════════════════════════╗\n";
        std::cout << "  SYSTEM : " << name << "  [" << role << "]  ("
                  << ip << ":" << port << ")\n";
        std::cout << "╚══════════════════════════════════════╝\n";

        ssh_session session = ssh_new();
        if (!session) { std::cerr << "[ERROR] ssh_new failed\n"; return; }

        if (!connectAndAuth(session, ip, user, pass, port)) {
            ssh_free(session);
            return;
        }

        std::cout << "✅ Connected as " << user << "\n";

        if (!install_path.empty())
            runCommand(session, "mkdir -p " + install_path, sudo_pass);

        std::string pm = detectPackageManager(session, sudo_pass);
        ensureDependencies(session, pm, sudo_pass);

        scpSourceFolder(session, source_local_path, source_remote_path,
                        excludes, sudo_pass);

        buildDllama(session, source_remote_path, sudo_pass);

        if (receive_model)
            scpModelFile(session, model_local_path, model_remote_path,
                         model_filename, sudo_pass);

        if (is_root) {
            startRoot(session, source_remote_path, model_remote_path,
                      worker_ips, worker_ports, nthreads, sudo_pass);
        } else {
            startWorker(session, source_remote_path, dllama_port,
                        nthreads, sudo_pass);
            worker_ips.push_back(ip);
            worker_ports.push_back(dllama_port);
        }

        ssh_disconnect(session);
        ssh_free(session);

        std::cout << "\n✅ Done with " << name << "\n";
    };

    // Workers first, then root
    for (const auto& w : workers) processSystem(w, false);
    for (const auto& r : roots)   processSystem(r, true);

    return 0;
}
