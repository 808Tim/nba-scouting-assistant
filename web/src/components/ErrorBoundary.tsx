import { Component, type ReactNode } from 'react'

/** Shows `fallback` if a child throws while rendering (e.g. no WebGL on this machine). */
export default class ErrorBoundary extends Component<{ fallback: ReactNode; children: ReactNode }, { failed: boolean }> {
  state = { failed: false }
  static getDerivedStateFromError() {
    return { failed: true }
  }
  render() {
    return this.state.failed ? this.props.fallback : this.props.children
  }
}
