# QrEmiX

Start with the [QrEmiX documentation](docs/README.md) when developing the library or writing an application that uses it.

For test or workflow changes, follow the [CI coverage and maintenance rules](docs/ci.md).

## Nimony compatibility

QrEmiX evolves with Nimony. Never patch a working Nimony compiler to preserve
QrEmiX syntax, APIs or assumptions about the compiler. Adapt QrEmiX when
Nimony changes. A missing feature or an intentional change is not a bug.
Reproduce a suspected compiler defect on the supported revision before
proposing a fix. Keep compiler installations and user checkouts intact.
