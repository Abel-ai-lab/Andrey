//! Link settings for a Python extension module built by cargo alone.

fn main() {
    pyo3_build_config::add_extension_module_link_args();
}
