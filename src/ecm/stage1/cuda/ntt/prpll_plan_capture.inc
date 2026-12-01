// SPDX-License-Identifier: GPL-3.0-only
// Included in the isolated PRPLL CUDA shim, after its buffer registry.
#include <atomic>
namespace ecmPrpllPlan {

static mutex imagesMutex;
static map<CUmodule, string> images;
static map<CUmodule, size_t> moduleIds;
static map<cl_mem, size_t> bufferIds;
static unordered_set<cl_mem> constants;
static filesystem::path directory;
static vector<string> phases;
static vector<string> launches;
static cl_command_queue queue{};
static bool recording{};
static std::atomic<bool> enabled{};

void setCapture(bool active) {
  std::lock_guard lock(imagesMutex);
  images.clear();
  moduleIds.clear();
  bufferIds.clear();
  constants.clear();
  phases.clear();
  launches.clear();
  queue = nullptr;
  recording = false;
  enabled = active;
}

static void write(const filesystem::path& path, const void* data, size_t bytes) {
  ofstream out(path, ios::binary);
  if (!out.write(static_cast<const char*>(data), bytes) || !out.flush()) {
    throw runtime_error("could not write the 3161 plan");
  }
}

static void keepImage(cl_program program) {
  if (!enabled) { return; }
  lock_guard lock(imagesMutex);
  if (!images.contains(program->module)) {
    images.emplace(program->module, program->cubin.empty()
        ? program->ptx + '\0' : program->cubin);
  }
}

void configure(const filesystem::path& path, cl_command_queue q, const vector<cl_mem>& initialized) {
  directory = path;
  filesystem::create_directories(directory);
  queue = q;
  constants.insert(initialized.begin(), initialized.end());
}

void begin() { recording = true; }

void end(const char* name) {
  recording = false;
  if (launches.empty()) { throw runtime_error("empty 3161 plan phase"); }
  string phase = "phase " + string(name) + " " + to_string(launches.size()) + '\n';
  for (const auto& launch : launches) { phase += launch; }
  phases.push_back(std::move(phase));
  launches.clear();
}

static bool capture(cl_command_queue q, cl_kernel k, unsigned gx, unsigned gy,
                    unsigned bx, unsigned by, void** args) {
  if (!recording) { return false; }
  if (q != queue || k->pdl) { throw runtime_error("3161 export requires one stream without PDL"); }
  const auto [module, isNew] = moduleIds.try_emplace(k->parentModule, moduleIds.size());
  if (isNew) {
    lock_guard lock(imagesMutex);
    const auto& image = images.at(k->parentModule);
    write(directory / ("image-" + to_string(module->second) + ".bin"), image.data(), image.size());
  }
  ostringstream launch;
  launch << module->second << ' ' << k->name << ' ' << gx << ' ' << gy << ' '
         << bx << ' ' << by << ' ' << k->numArgs << '\n';
  lock_guard lock(g_allocatedBuffersMutex);
  for (int i = 0; i < k->numArgs; ++i) {
    uint64_t value{};
    if (k->argSizes[i] == 0 || k->argSizes[i] > sizeof(value)) {
      throw runtime_error("unsupported 3161 kernel argument");
    }
    memcpy(&value, args[i], k->argSizes[i]);
    cl_mem buffer = nullptr;
    if (k->argSizes[i] == sizeof(CUdeviceptr)) {
      for (auto mem : g_allocatedBuffers) {
        if (mem->ptr == value) { buffer = mem; break; }
      }
    }
    if (buffer) {
      const auto id = bufferIds.try_emplace(buffer, bufferIds.size()).first->second;
      launch << "b " << id << '\n';
    } else {
      launch << "v " << value << '\n';
    }
  }
  launches.push_back(launch.str());
  return true;
}

void finish(unsigned type, unsigned p, unsigned n, uint64_t maxExp, cl_mem input, cl_mem checksum, cl_mem persistent,
            cl_mem current, cl_mem right) {
  int major{}, minor{};
  const auto device = queue->context->dev;
  if (cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device) != CUDA_SUCCESS ||
      cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device) != CUDA_SUCCESS) {
    throw runtime_error("could not identify the plan device");
  }
  ostringstream plan;
  if (type == 74) {
    if (p > maxExp) throw runtime_error("guarded FFT323161 plan exceeds the PRPLL exponent limit");
    plan << "ECM_PRPLL_PLAN_V3\n" << type << ' ' << p << ' ' << n << ' ' << major * 10 + minor << ' ' << maxExp << '\n';
  } else {
    plan << "ECM_PRPLL_PLAN_V2\n" << type << ' ' << p << ' ' << n << ' ' << major * 10 + minor << '\n';
  }
  plan << bufferIds.at(input) << ' ' << bufferIds.at(checksum) << ' ' << bufferIds.at(persistent) << ' '
       << bufferIds.at(current) << ' ' << bufferIds.at(right) << '\n'
       << bufferIds.size() << ' ' << moduleIds.size() << '\n';
  vector<cl_mem> buffers(bufferIds.size());
  for (const auto& [buffer, id] : bufferIds) { buffers[id] = buffer; }
  for (size_t i = 0; i < buffers.size(); ++i) {
    const auto buffer = buffers[i];
    const bool initialized = constants.contains(buffer);
    plan << buffer->size << ' ' << initialized << '\n';
    if (initialized) {
      vector<char> bytes(buffer->size);
      if (cuMemcpyDtoH(bytes.data(), buffer->ptr, bytes.size()) != CUDA_SUCCESS) {
        throw runtime_error("could not copy a 3161 constant table");
      }
      write(directory / ("buffer-" + to_string(i) + ".bin"), bytes.data(), bytes.size());
    }
  }
  for (const auto& phase : phases) { plan << phase; }
  const string manifest = plan.str();
  write(directory / "plan.txt", manifest.data(), manifest.size());
}

} // namespace ecmPrpllPlan
