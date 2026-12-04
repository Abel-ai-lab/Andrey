//! Andrey's core: computation shared by every binding. No Python types and no third-party crate.

pub mod kernel;
pub mod orient;

/// The binding interface's number; a binding refuses a core with another number.
pub const ABI: u32 = 1;

#[cfg(test)]
mod tests {
    use super::orient::meek;

    /// Meek's rule 1 on a -> b - c with a and c not adjacent orients b -> c.
    #[test]
    fn meek_rule_one_orients_the_chain() {
        // `i -> j` is a tail (1) at `adj[i * d + j]` and an arrow (2) at `adj[j * d + i]`.
        let d = 3;
        let mut adj = vec![0i8; d * d];
        (adj[1], adj[d]) = (1, 2); // a -> b
        (adj[d + 2], adj[2 * d + 1]) = (1, 1); // b - c
        meek(&mut adj, d, &[]);
        assert_eq!((adj[d + 2], adj[2 * d + 1]), (1, 2));
    }
}
