// A stand-in for Max, so the externals' real code can run in a test program.
//
// Min's mock kernel stubs out most of Max. The functions defined here replace the stubs that the externals
// depend on: dictionaries, buffer~, outlets, clocks, and work deferred to the main thread. Include this after
// the external's source file.
#pragma once
#include "c74_min.h"

#include <CoreFoundation/CoreFoundation.h>
#include <algorithm>
#include <atomic>
#include <cstdarg>
#include <dlfcn.h>
#include <filesystem>
#include <functional>
#include <map>
#include <mutex>
#include <set>
#include <thread>
#include <unistd.h>
#include <vector>

namespace fake {

using c74::max::t_atom;
using c74::max::t_object;

inline std::recursive_mutex mutex; // guards everything below
inline const std::thread::id main_thread = std::this_thread::get_id();
inline std::atomic<int> sends_off_main_thread{0};

// ---- Dictionaries

struct dict {
    t_object header{};
    std::string name;
    std::vector<std::string> order;
    std::map<std::string, std::vector<t_atom>> entries;
};
inline std::set<void*> dicts;
inline std::map<std::string, dict*> named_dicts;

inline dict* as_dict(const void* d) { return static_cast<dict*>(const_cast<void*>(d)); }

inline dict* find_dict(const c74::min::min_dict& d) { return named_dicts.at(d.name().c_str()); }

inline dict* child(dict* d, const std::string& key) {
    auto entry = d->entries.find(key);
    if (entry == d->entries.end()) {
        return nullptr;
    }
    auto* object = c74::max::atom_getobj(&entry->second[0]);
    return dicts.count(object) ? as_dict(object) : nullptr;
}

inline std::vector<double> numbers(dict* d, const std::string& key) {
    std::vector<double> result;
    if (d->entries.count(key)) {
        for (auto& a : d->entries[key]) {
            result.push_back(c74::max::atom_getfloat(&a));
        }
    }
    return result;
}

inline std::string text(dict* d, const std::string& key) { return c74::max::atom_getsym(&d->entries.at(key)[0])->s_name; }

// ---- buffer~

struct buffer {
    long frames, channels;
    std::vector<float> samples;
};
struct buffer_ref {
    t_object header{};
    std::string name;
};
inline std::map<std::string, buffer> buffers;

// A buffer~ holding the same value in every sample.
inline void add_buffer(const std::string& name, long frames, float value) { buffers[name] = {frames, 1, std::vector<float>(frames, value)}; }

inline buffer* as_buffer(void* b) { return static_cast<buffer*>(b); }

// ---- Clocks and deferred work. Nothing fires by itself, tests call run_clocks() and run_main_thread().

struct callback {
    t_object header{};
    void* owner;
    c74::max::method function;
    std::atomic<bool> pending{false};
};
inline std::set<callback*> qelems, clocks;

inline void run_pending(std::set<callback*>& callbacks) {
    std::set<callback*> current;
    {
        std::scoped_lock lock(mutex);
        current = callbacks;
    }
    for (auto* c : current) {
        if (c->pending.exchange(false)) {
            reinterpret_cast<void (*)(void*)>(c->function)(c->owner);
        }
    }
}
inline void run_main_thread() { run_pending(qelems); }
inline void run_clocks() {
    run_pending(clocks);
    run_main_thread();
}

// Keeps running clocks and deferred work until done() or 30 seconds have passed.
inline bool wait_until(const std::function<bool()>& done) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (!done()) {
        if (std::chrono::steady_clock::now() > deadline) {
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        run_clocks();
    }
    return true;
}

// ---- The Max console

// Everything posted so far, as "post: ...", "warning: ..." or "error: ...".
inline std::vector<std::string> console;

inline void add_to_console(const char* kind, const char* format, va_list values) {
    char text[4096];
    vsnprintf(text, sizeof text, format, values);
    std::scoped_lock lock(mutex);
    console.push_back(std::string(kind) + ": " + text);
    std::printf("%s\n", console.back().c_str());
}

inline bool posted(const std::string& text) {
    std::scoped_lock lock(mutex);
    return std::any_of(console.begin(), console.end(), [&](auto& line) { return line.find(text) != std::string::npos; });
}

// ---- Files

// A folder for this process, deleted when it exits.
inline const std::filesystem::path& temp_folder() {
    struct folder {
        std::filesystem::path path = std::filesystem::temp_directory_path() / ("nn_terrain_test_" + std::to_string(getpid()));
        folder() { std::filesystem::create_directories(path); }
        ~folder() { std::filesystem::remove_all(path); }
    };
    static folder f;
    return f.path;
}

// The mock's version of a function that is replaced below.
template <class function>
function* original(const char* name) {
    return reinterpret_cast<function*>(dlsym(RTLD_NEXT, name));
}

} // namespace fake

namespace c74::max {
extern "C" {

t_dictionary* dictionary_new() {
    std::scoped_lock lock(fake::mutex);
    auto* d = new fake::dict;
    fake::dicts.insert(d);
    return (t_dictionary*)d;
}
t_dictionary* dictobj_register(t_dictionary* d, t_symbol** name) {
    std::scoped_lock lock(fake::mutex);
    fake::as_dict(d)->name = (*name)->s_name;
    fake::named_dicts[(*name)->s_name] = fake::as_dict(d);
    return d;
}
t_dictionary* dictobj_findregistered_retain(t_symbol* name) {
    std::scoped_lock lock(fake::mutex);
    auto found = fake::named_dicts.find(name->s_name);
    return found == fake::named_dicts.end() ? nullptr : (t_dictionary*)found->second;
}
t_max_err dictobj_release(t_dictionary*) { return 0; }
t_symbol* dictobj_namefromptr(t_dictionary* d) { return gensym(fake::as_dict(d)->name.c_str()); }
t_max_err dictionary_clear(t_dictionary* d) {
    std::scoped_lock lock(fake::mutex);
    fake::as_dict(d)->entries.clear();
    fake::as_dict(d)->order.clear();
    return 0;
}
long dictionary_hasentry(const t_dictionary* d, t_symbol* key) { return fake::as_dict(d)->entries.count(key->s_name); }
t_max_err dictionary_appendatoms(t_dictionary* d, t_symbol* key, long count, t_atom* values) {
    std::scoped_lock lock(fake::mutex);
    if (!dictionary_hasentry(d, key)) {
        fake::as_dict(d)->order.push_back(key->s_name);
    }
    fake::as_dict(d)->entries[key->s_name].assign(values, values + count);
    return 0;
}
t_max_err dictionary_appendatom(t_dictionary* d, t_symbol* key, t_atom* value) { return dictionary_appendatoms(d, key, 1, value); }
t_max_err dictionary_getatoms(const t_dictionary* d, t_symbol* key, long* count, t_atom** values) {
    auto& entry = fake::as_dict(d)->entries[key->s_name];
    *count = entry.size();
    *values = entry.data();
    return 0;
}
t_atom_long dictionary_getentrycount(const t_dictionary* d) { return fake::as_dict(d)->entries.size(); }
t_max_err dictionary_copyunique(t_dictionary* to, t_dictionary* from) {
    for (auto& key : fake::as_dict(from)->order) {
        auto& entry = fake::as_dict(from)->entries[key];
        if (!dictionary_hasentry(to, gensym(key.c_str()))) {
            dictionary_appendatoms(to, gensym(key.c_str()), entry.size(), entry.data());
        }
    }
    return 0;
}
t_max_err dictionary_clone_to_existing(const t_dictionary* from, t_dictionary* to) {
    dictionary_clear(to);
    return dictionary_copyunique(to, (t_dictionary*)from);
}
t_max_err dictionary_getkeys(const t_dictionary* d, long* count, t_symbol*** keys) {
    auto& order = fake::as_dict(d)->order;
    *count = order.size();
    *keys = (t_symbol**)malloc(sizeof(t_symbol*) * (order.size() + 1));
    for (size_t i = 0; i < order.size(); i++) {
        (*keys)[i] = gensym(order[i].c_str());
    }
    return 0;
}
void dictionary_freekeys(t_dictionary*, long, t_symbol** keys) { free(keys); }
t_symbol* symbol_unique() {
    static int count = 0;
    return gensym(("u" + std::to_string(++count)).c_str());
}

t_buffer_ref* buffer_ref_new(t_object*, t_symbol* name) { return (t_buffer_ref*)new fake::buffer_ref{{}, name->s_name}; }
void buffer_ref_set(t_buffer_ref* r, t_symbol* name) { ((fake::buffer_ref*)r)->name = name->s_name; }
t_atom_long buffer_ref_exists(t_buffer_ref* r) { return fake::buffers.count(((fake::buffer_ref*)r)->name); }
t_buffer_obj* buffer_ref_getobject(t_buffer_ref* r) {
    auto found = fake::buffers.find(((fake::buffer_ref*)r)->name);
    return found == fake::buffers.end() ? nullptr : (t_buffer_obj*)&found->second;
}
t_max_err buffer_ref_notify(t_buffer_ref*, t_symbol*, t_symbol*, void*, void*) { return 0; }
void buffer_view(t_buffer_obj*) {}
t_atom_long buffer_getframecount(t_buffer_obj* b) { return b ? fake::as_buffer(b)->frames : 0; }
t_atom_long buffer_getchannelcount(t_buffer_obj* b) { return b ? fake::as_buffer(b)->channels : 0; }
t_max_err buffer_getinfo(t_buffer_obj* b, t_buffer_info* info) {
    info->b_samples = b ? fake::as_buffer(b)->samples.data() : nullptr;
    return 0;
}
t_max_err buffer_edit_begin(t_buffer_obj*) { return 0; }
t_max_err buffer_edit_end(t_buffer_obj*, long) { return 0; }

short systhread_ismainthread() { return std::this_thread::get_id() == fake::main_thread; }
short systhread_istimerthread() { return 0; }
t_qelem* qelem_new(void* owner, method function) {
    std::scoped_lock lock(fake::mutex);
    return (t_qelem*)*fake::qelems.insert(new fake::callback{{}, owner, function}).first;
}
void qelem_set(t_qelem* q) { ((fake::callback*)q)->pending = true; }
void qelem_free(t_qelem* q) {
    std::scoped_lock lock(fake::mutex);
    fake::qelems.erase((fake::callback*)q);
}
t_clock* clock_new(void* owner, method function) {
    std::scoped_lock lock(fake::mutex);
    return (t_clock*)*fake::clocks.insert(new fake::callback{{}, owner, function}).first;
}
void clock_fdelay(t_clock* c, double) { ((fake::callback*)c)->pending = true; }
void clock_unset(t_clock* c) { ((fake::callback*)c)->pending = false; }

t_max_err object_free(void* object) {
    {
        std::scoped_lock lock(fake::mutex);
        fake::clocks.erase((fake::callback*)object);
        const bool ours = !object || fake::dicts.count(object) || ((t_object*)object)->o_magic == 0;
        if (ours) {
            return 0;
        }
    }
    return fake::original<t_max_err(void*)>("object_free")(object);
}

void* outlet_anything(t_outlet* outlet, t_symbol* message, short count, t_atom* values) {
    fake::sends_off_main_thread += !systhread_ismainthread();
    std::scoped_lock lock(fake::mutex);
    return fake::original<void*(void*, t_symbol*, short, t_atom*)>("outlet_anything")(outlet, message, count, values);
}
void* outlet_list(t_outlet* outlet, t_symbol*, short count, t_atom* values) { return outlet_anything(outlet, gensym("list"), count, values); }
void* outlet_int(t_outlet* outlet, t_atom_long value) {
    fake::sends_off_main_thread += !systhread_ismainthread();
    std::scoped_lock lock(fake::mutex);
    return fake::original<void*(void*, t_atom_long)>("outlet_int")(outlet, value);
}

t_max_err atom_gettext(long count, t_atom* values, long* size, char** text, long) {
    std::string joined;
    for (long i = 0; i < count; i++) {
        const c74::min::atom value(values + i);
        joined += (i ? " " : "") + std::string(value);
    }
    *text = strdup(joined.c_str()); // the caller frees it
    *size = joined.size();
    return 0;
}
void object_post(t_object*, const char* format, ...) {
    va_list values;
    va_start(values, format);
    fake::add_to_console("post", format, values);
    va_end(values);
}
void object_warn(t_object*, const char* format, ...) {
    va_list values;
    va_start(values, format);
    fake::add_to_console("warning", format, values);
    va_end(values);
}
void object_error(t_object*, const char* format, ...) {
    va_list values;
    va_start(values, format);
    fake::add_to_console("error", format, values);
    va_end(values);
}

long attr_args_offset(short count, t_atom*) { return count; }
short locatefile_extended(char* name, short* folder, t_fourcc* type, const t_fourcc*, short) {
    *folder = 0;
    *type = 0;
    return !std::filesystem::exists(name);
}
t_max_err path_toabsolutesystempath(const short, const char* in, char* out) {
    strcpy(out, in);
    return 0;
}

using t_sequence = std::vector<c74::min::atoms>;
t_sequence* object_getoutput(void* object, int outlet); // from the mock

} // extern "C"
} // namespace c74::max

// ---- Tests

// An object of an external's class T, driven as a patch would drive it.
template <class T>
struct hosted {
    hosted(c74::min::atoms args) {
        static const bool registered = (ext_main(nullptr), true);
        wrapper = c74::min::wrapper_new<T>(c74::max::gensym("test"), args.size(), args.empty() ? nullptr : &args[0]);
    }
    ~hosted() {
        if (wrapper) {
            c74::max::object_free(wrapper);
        }
    }
    hosted(const hosted&) = delete;

    bool created() const { return wrapper != nullptr; }
    T& object() { return wrapper->m_min_object; }
    c74::max::t_object* max_object() { return reinterpret_cast<c74::max::t_object*>(wrapper); }

    // Sends a message to the object. As in Max, one it doesn't know goes to its "anything" message if it has one.
    void send(const std::string& name, c74::min::atoms args = {}) {
        auto& messages = object().messages();
        auto message = messages.find(name);
        if (message == messages.end()) {
            args.insert(args.begin(), c74::min::symbol(name));
            message = messages.find("anything");
        }
        (*message->second)(args);
    }

    void set(const std::string& attribute, c74::min::atom value) { object().attributes().at(attribute)->set({value}, false, false); }

    // Plays one signal vector through the function that Max's audio thread calls.
    void perform(std::vector<std::vector<double>>& in, std::vector<std::vector<double>>& out, long frames) {
        std::vector<double*> in_channels, out_channels;
        for (auto& channel : in) in_channels.push_back(channel.data());
        for (auto& channel : out) out_channels.push_back(channel.data());
        c74::min::performer<T>::perform(wrapper, nullptr, in_channels.data(), in.size(), out_channels.data(), out.size(), frames, 0, nullptr);
    }

    // Calls a method that the external registered for Max itself to call, e.g. "inputchanged".
    bool has_max_method(const char* name) { return c74::max::object_method_direct_getmethod(max_object(), c74::max::gensym(name)); }
    long call_max_method(const char* name, long index, long count) {
        auto function = c74::max::object_method_direct_getmethod(max_object(), c74::max::gensym(name));
        return reinterpret_cast<long (*)(c74::max::t_object*, long, long)>(function)(max_object(), index, count);
    }

    // Everything sent from an outlet so far.
    c74::max::t_sequence& output(int outlet) { return *c74::max::object_getoutput(wrapper, outlet); }

private:
    c74::min::minwrap<T>* wrapper;
};

namespace fake {
inline std::map<std::string, void (*)()> tests;
inline int failures = 0;
} // namespace fake

#define TEST(name)                                                                                                     \
    static void test_##name();                                                                                         \
    static const bool added_##name = (fake::tests[#name] = test_##name, true);                                         \
    static void test_##name()

#define CHECK(condition)                                                                                               \
    do {                                                                                                               \
        const bool passed = (condition);                                                                               \
        fake::failures += !passed;                                                                                     \
        std::printf("%s line %d: %s\n", passed ? "ok  " : "FAIL", __LINE__, #condition);                               \
        std::fflush(stdout);                                                                                           \
    } while (0)

#define SKIP(reason)                                                                                                   \
    do {                                                                                                               \
        std::puts("skipped, " reason);                                                                                 \
        std::exit(77); /* SKIP_RETURN_CODE in CMakeLists.txt */                                                        \
    } while (0)

int main(int argc, char** argv) {
    auto test = argc == 2 ? fake::tests.find(argv[1]) : fake::tests.end();
    if (test == fake::tests.end()) {
        std::puts("Give the name of one test:");
        for (auto& [name, function] : fake::tests) {
            std::puts(name.c_str());
        }
        return 2;
    }
    test->second();
    return fake::failures != 0;
}
